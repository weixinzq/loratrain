import httpx

from ...core.config import Config
from .base import Booru, BooruError, Estimate, Post, QueryPlan, TagInfo
from .danbooru import Danbooru
from .pixiv import Pixiv
from .yandere import Yandere


def create_source(name: str, client: httpx.AsyncClient, config: Config,
                  min_score: int = 0, min_res: int = 0, sort: str = "date_desc") -> Booru:
    if name == "pixiv":
        return Pixiv(client, config, min_score, min_res, sort=sort)
    sources = {"danbooru": Danbooru, "yandere": Yandere}
    if name not in sources:
        raise BooruError(f"未知下载源: {name}")
    return sources[name](client, config, min_score, min_res)

__all__ = ["Booru", "BooruError", "Danbooru", "Pixiv", "Yandere", "Estimate", "Post", "QueryPlan", "TagInfo", "create_source"]
