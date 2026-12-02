from collections.abc import AsyncIterator

from .base import Booru, BooruError, Estimate, Page, Post, Sample, tally


class PagedBooru(Booru):
    """没有总数接口的源：估算只读前两页，下载从同一位置继续。"""

    async def fetch_page(self, tags: str, before_id: int | str | None) -> Page:
        raise NotImplementedError

    async def _pages(self, tags: str, cached: list[Page]) -> AsyncIterator[Page]:
        cursor: int | str | None = None
        saved = iter(cached)
        while True:
            page = next(saved, None)
            if page is None:
                page = await self.fetch_page(tags, cursor)
            following = page.next_url or page.min_id
            if following is not None and following == cursor:
                raise BooruError(f"{self.name} 返回了重复的分页位置")
            yield page
            if following is None:
                return
            cursor = following

    async def _estimate_pages(self, tags: str, limit: int, cache: list[Page] | None = None) -> Estimate:
        sample = Sample(0, [])
        async for page in self._pages(tags, []):
            if cache is not None:
                cache.append(page)
            sample.raw_count += page.raw_count
            sample.posts.extend(page.posts)
            limit -= 1
            if not limit:
                break
        estimate = tally(sample)
        estimate.partial = page.next_url is not None or page.min_id is not None
        if estimate.partial:
            estimate.exact = False
        return estimate

    async def estimate(self, tags: str) -> Estimate:
        self._first_pages.clear()
        return await self._estimate_pages(tags, 2, self._first_pages)

    async def quick_estimate(self, tags: str) -> Estimate:
        return await self._estimate_pages(tags, 1)

    async def count(self, tags: str) -> int:
        return (await self._estimate_pages(tags, 2)).post_count

    async def iter_posts(self, tags: str, id_below: int | None = None, id_above: int | None = None) -> AsyncIterator[Post]:
        async for page in self._pages(tags, self._first_pages):
            for post in page.posts:
                if (id_below is None or post.id < id_below) and (id_above is None or post.id > id_above):
                    yield post
