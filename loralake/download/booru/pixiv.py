import asyncio
import time
from pathlib import PurePosixPath
from typing import Any

import httpx

from ...core.config import Config
from ...core.net import request
from ...preprocess.tags import canonical_tag
from .base import IMAGE_EXTENSIONS, BooruError, Page, Post, QueryPlan, TagInfo
from .paged import PagedBooru

API = "https://app-api.pixiv.net"
SEARCH = "/v1/search/illust"
# Pixiv 公共移动客户端的 OAuth 参数；账号授权来自用户自己的 refresh token。
CLIENT_ID = "MOBrBDS8blbauoSck0ZfDbtuzpyT"
CLIENT_SECRET = "lsACyCD94FhDUtGTXi3QzcFE2uU1hqtDaKeqrdwj"
APP_HEADERS = {"User-Agent": "PixivIOSApp/7.13.3 (iOS 14.6; iPhone13,2)", "App-OS": "ios",
               "App-OS-Version": "14.6", "Accept-Language": "en-US"}


class Pixiv(PagedBooru):
    name = "pixiv"
    download_headers = {"Referer": "https://www.pixiv.net/"}

    def __init__(self, client: httpx.AsyncClient, config: Config, min_score: int = 0, min_res: int = 0,
                 sort: str = "date_desc") -> None:
        super().__init__(client, config, min_score, min_res)
        self.sort = sort
        if not config.pixiv_refresh_token:
            raise BooruError("使用 Pixiv 下载源需要在 config 中填写 PIXIV_REFRESH_TOKEN")
        self._refresh_token = config.pixiv_refresh_token
        self._access_token = ""
        self._expires_at = 0.0
        self._auth_lock = asyncio.Lock()

    async def _token(self) -> str:
        async with self._auth_lock:
            if self._access_token and time.monotonic() < self._expires_at:
                return self._access_token
            form = {"client_id": CLIENT_ID, "client_secret": CLIENT_SECRET, "grant_type": "refresh_token",
                    "refresh_token": self._refresh_token, "include_policy": "true"}
            response = await request(self.client, "POST", "https://oauth.secure.pixiv.net/auth/token",
                                     headers=APP_HEADERS, data=form)
            if response.is_error:
                raise BooruError(f"Pixiv 授权失败 (HTTP {response.status_code})，请检查 PIXIV_REFRESH_TOKEN")
            try:
                data = response.json()
                data = data.get("response", data)
                self._access_token = data["access_token"]
                self._refresh_token = data.get("refresh_token") or self._refresh_token
                self._expires_at = time.monotonic() + int(data["expires_in"]) - 30
            except (ValueError, TypeError, KeyError):
                raise BooruError("Pixiv 返回的授权信息无效") from None
            return self._access_token

    async def _get(self, url: str, params: dict[str, str] | None = None) -> dict[str, Any]:
        for attempt in range(2):
            token = await self._token()
            response = await request(self.client, "GET", url, params=params,
                                     headers={**APP_HEADERS, "Authorization": f"Bearer {token}"})
            if response.status_code != 401 or attempt:
                break
            if token == self._access_token:
                self._expires_at = 0
        if response.is_error:
            raise BooruError(self.describe_error(response))
        try:
            return response.json()
        except ValueError:
            raise BooruError("Pixiv 返回了无法解析的内容") from None

    async def plan_query(self, tags: str, include: frozenset[str], exclude: frozenset[str]) -> QueryPlan:
        self.local_include = include
        self.local_exclude = frozenset(t.lstrip("-") for t in exclude)
        return QueryPlan(tags, self.local_include, self.local_exclude)

    def local_matcher(self, tags: str):
        # 服务端做部分匹配，已保存的译名无法精确重放搜索。
        return None

    async def fetch_page(self, tags: str, before_id: int | str | None) -> Page:
        if before_id is None:
            data = await self._get(API + SEARCH, {"word": tags, "search_target": "partial_match_for_tags",
                                                  "sort": self.sort})
        else:
            url = httpx.URL(str(before_id))
            if url.copy_with(query=None) != httpx.URL(API + SEARCH):
                raise BooruError("Pixiv 返回了无效的分页地址")
            data = await self._get(str(url))
        items = data["illusts"]
        posts = []
        for item in items:
            if item.get("illust_ai_type") == 2 or item.get("type") != "illust":
                continue
            general = [canonical_tag(tag.get("translated_name") or tag["name"]) for tag in item.get("tags", [])]
            artist = item.get("user", {}).get("name")
            urls = [p["image_urls"].get("original") for p in item.get("meta_pages", [])]
            if not urls:
                urls = [item.get("meta_single_page", {}).get("original_image_url")]
            for index, url in enumerate(urls):
                if not url:
                    continue
                ext = PurePosixPath(httpx.URL(url).path).suffix[1:].lower()
                if ext not in IMAGE_EXTENSIONS:
                    continue
                post = Post(site=self.name, id=item["id"] * 1000 + index, md5="", file_url=url, file_ext=ext,
                            width=item.get("width") or 0, height=item.get("height") or 0,
                            score=item.get("total_bookmarks") or 0, rating="explicit" if item.get("x_restrict") else "general",
                            tags={"general": general, "artist": [artist] if artist else []},
                            created_at=item.get("create_date") or "", source_url=f"https://www.pixiv.net/artworks/{item['id']}")
                if self.keeps(post):
                    posts.append(post)
        return Page(len(items), None, posts, data.get("next_url"))

    async def search_tags(self, query: str, limit: int) -> list[TagInfo]:
        data = await self._get(API + "/v2/search/autocomplete", {"word": query})
        return [TagInfo(tag["name"], "general", 0) for tag in data["tags"][:limit]]
