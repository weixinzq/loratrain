from datetime import UTC, datetime
from pathlib import PurePosixPath
from urllib.parse import urlsplit

from .base import IMAGE_EXTENSIONS, Page, Post, QueryPlan, TagInfo
from .paged import PagedBooru


class Yandere(PagedBooru):
    name = "yandere"
    base_url = "https://yande.re"
    rating_names = {"s": "general", "q": "questionable", "e": "explicit"}

    async def _get(self, path, params):
        if self.config.yandere_login and self.config.yandere_password_hash:
            params.update(login=self.config.yandere_login, password_hash=self.config.yandere_password_hash)
        return await self.get_json(self.base_url + path, params)

    async def plan_query(self, tags: str, include: frozenset[str], exclude: frozenset[str]) -> QueryPlan:
        terms = [*tags.split(), *sorted(include), *sorted(f"-{tag.lstrip('-')}" for tag in exclude)]
        if not {"ai-generated", "-ai-generated"}.intersection(terms):
            terms.append("-ai-generated")
        return QueryPlan(" ".join(terms))

    async def fetch_page(self, tags: str, before_id: int | str | None) -> Page:
        query = tags if before_id is None else f"{tags} id:<{before_id}"
        items = await self._get("/post.json", {"tags": query, "limit": self.page_size})
        posts = []
        for item in items:
            url = item.get("file_url") or ""
            ext = (item.get("file_ext") or PurePosixPath(urlsplit(url).path).suffix.lstrip(".")).lower()
            if not url or ext not in IMAGE_EXTENSIONS:
                continue
            created = item.get("created_at")
            post = Post(
                site=self.name, id=item["id"], file_url=url, file_ext=ext, md5=item.get("md5") or "",
                width=item.get("width") or 0, height=item.get("height") or 0, file_size=item.get("file_size"),
                score=item.get("score") or 0, rating=self.rating_names.get(item.get("rating"), ""),
                tags={"general": (item.get("tags") or "").split()}, source_url=item.get("source") or "",
                created_at=datetime.fromtimestamp(created, UTC).isoformat() if created is not None else "",
            )
            if self.keeps(post):
                posts.append(post)
        cursor = min(item["id"] for item in items) if len(items) == self.page_size else None
        return Page(len(items), cursor, posts)

    async def search_tags(self, query: str, limit: int) -> list[TagInfo]:
        categories = {0: "general", 1: "artist", 3: "copyright", 4: "character", 5: "meta"}
        items = await self._get("/tag.json", {"name": f"*{query}*", "order": "count", "limit": limit})
        return [TagInfo(item["name"], categories.get(item.get("type"), "general"), item.get("count") or 0)
                for item in items[:limit]]
