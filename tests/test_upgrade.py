import io
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import httpx
from PIL import Image
from typer.testing import CliRunner

from loralake.cli import app
from loralake.core.config import Config
from loralake.core.dataset import available_records
from loralake.download.booru import Yandere
from loralake.preprocess.anima import AnimaCaptionOptions, anima_caption
from loralake.preprocess.curation import Curation
from loralake.preprocess.dedup import DedupResult
from loralake.preprocess.review import ReviewSession
from loralake.presets import load_preset
from loralake.train import commands as training
from loralake.train.models import AnimaModels
from loralake.train.settings import check_settings


def png(size=(256, 384), color="blue"):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, "PNG")
    return buffer.getvalue()


class UpgradeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.config = replace(Config.load(self.root / "config"), dataset_dir=self.root / "datasets",
                              derived_dir=self.root / "derived", output_dir=self.root / "output",
                              cache_dir=self.root / "cache", pixiv_refresh_token="test-refresh")
        self.enterContext(patch.object(Config, "load", return_value=self.config))
        self.runner = CliRunner()

    def cli(self, *args, code=0):
        result = self.runner.invoke(app, list(map(str, args)), catch_exceptions=False)
        self.assertEqual(result.exit_code, code, result.output)
        return result.output

    def mock_http(self, handler):
        def make_client(config):
            return httpx.AsyncClient(transport=httpx.MockTransport(handler))
        self.enterContext(patch("loralake.download.commands.make_client", make_client))

    def test_yandere_filter_and_original(self):
        content = png()
        raw = dict(id=7, md5="", file_url="https://cdn.example/orig.png", sample_url="https://cdn.example/sample.jpg",
                   width=256, height=384, score=15, rating="s", created_at=1704067200, tags="blue tag",
                   file_size=len(content))
        calls = []
        self.config.yandere_login = "name"
        self.config.yandere_password_hash = "hash"
        def handler(req):
            if req.url.host == "cdn.example":
                self.assertEqual(req.url.path, "/orig.png")
                self.assertFalse(req.url.params)
                calls.append("image")
                return httpx.Response(200, content=content)
            self.assertEqual(req.url.params["password_hash"], "hash")
            if req.url.path == "/tag.json":
                self.assertEqual(req.url.params["name"], "*tag*")
                return httpx.Response(200, json=[dict(name="tag", type=4, count=5)])
            self.assertEqual(req.url.params["tags"], "tag")
            return httpx.Response(200, json=[raw, dict(raw, id=6, score=14), dict(raw, id=5, height=255),
                                             dict(raw, id=4, file_url="")])
        self.mock_http(handler)
        self.assertIn("角色", self.cli("-s", "tag", "--source", "yandere"))
        args = ["-d", "tag", "--source", "yandere", "--min-score", 15, "--min-res", 256, "-y", "--mirror"]
        self.cli(*args)
        dataset = self.config.dataset_dir / "yandere_tag"
        self.assertEqual(available_records(dataset)[0].file, "yandere_7.webp")
        with patch("loralake.download.downloader.convert_to_webp", side_effect=AssertionError):
            self.cli(*args, "--keep-original")
            self.cli(*args, "--keep-original")
        self.assertEqual(calls, ["image", "image"])
        record, = available_records(dataset)
        self.assertEqual((record.file, record.rating, record.year, record.score), ("yandere_7.png", "general", 2024, 15))
        self.assertEqual((dataset / record.file).read_bytes(), content)

    def test_yandere_continues_after_filtered_pages(self):
        content = png()
        queries = []

        def handler(req):
            if req.url.host == "cdn.example":
                return httpx.Response(200, content=content)
            query = req.url.params["tags"]
            queries.append(query)
            ids = [5, 4] if "id:<" not in query else ([3, 2] if "id:<4" in query else [1])
            return httpx.Response(200, json=[dict(id=i, score=10 if i == 1 else 0, width=256, height=384,
                                                  file_url=f"https://cdn.example/{i}.png") for i in ids])

        self.mock_http(handler)
        with patch.object(Yandere, "page_size", 2):
            self.cli("-d", "tag", "--source", "yandere", "--include", "portrait", "--exclude", "sketch",
                     "--min-score", 10, "-y")
        query = "tag portrait -sketch"
        self.assertEqual(queries, [query, query + " id:<4", query + " id:<2"])
        record, = available_records(self.config.dataset_dir / "yandere_tag")
        self.assertEqual(record.id, 1)

    def test_yandere_overflow_filters_on_paginated_results(self):
        queries = []
        content = png()
        def handler(req):
            if req.url.host == "cdn.example":
                self.assertEqual(req.url.path, "/1.png")
                return httpx.Response(200, content=content)
            query = req.url.params["tags"]
            queries.append(query)
            items = [(3, "blue"), (2, "portrait sketch")] if "id:<" not in query else [(1, "portrait")]
            return httpx.Response(200, json=[dict(id=i, tags=tags, file_url=f"https://cdn.example/{i}.png")
                                             for i, tags in items])
        self.mock_http(handler)
        with patch.object(Yandere, "page_size", 2):
            self.cli("-d", "a b c d", "--source", "yandere", "--include", "eyes,portrait",
                     "--exclude", "sketch", "--output", self.root / "filtered", "-y")
        self.assertEqual(queries, ["a b c d eyes", "a b c d eyes id:<2"])
        self.assertEqual([r.id for r in available_records(self.root / "filtered")], [1])

    def test_pixiv_pagination_filter_refresh_and_headers(self):
        base = dict(id=10, type="illust", illust_ai_type=1, width=256, height=384, total_bookmarks=1000,
                    user={"name": "Painter"}, tags=[{"name": "青", "translated_name": "Blue Hair"}],
                    meta_single_page={"original_image_url": "https://i.pximg.net/main.png"})
        api = "https://app-api.pixiv.net/v1/search/illust"
        pages = [
            [dict(base, illust_ai_type=2), dict(base, type="manga")],
            [dict(base, type="ugoira"), dict(base, total_bookmarks=999), dict(base, height=200)],
            [base, dict(base, id=11, meta_pages=[{"image_urls": {"original": f"https://i.pximg.net/p{i}.png"}}
                                                 for i in range(2)])],
        ]
        offsets, images, refreshes, searches = [], [], [], []
        def handler(req):
            if req.url.host == "oauth.secure.pixiv.net":
                self.assertIn(b"grant_type=refresh_token", req.content)
                refreshes.append(1)
                return httpx.Response(200, json={"response": {"access_token": f"test-{len(refreshes)}", "expires_in": 3600}})
            if req.url.host == "i.pximg.net":
                self.assertEqual(req.headers["Referer"], "https://www.pixiv.net/")
                self.assertNotIn("Authorization", req.headers)
                images.append(req.url.path)
                return httpx.Response(200, content=png())
            self.assertEqual(req.url.host, "app-api.pixiv.net")
            if req.headers["Authorization"] == "Bearer test-1":
                return httpx.Response(401)
            if req.url.path.endswith("autocomplete"):
                self.assertEqual(req.url.params["word"], "遐蝶")
                return httpx.Response(200, json={"tags": [{"name": "遐蝶"}]})
            offset = int(req.url.params.get("offset", "0"))
            if not offset:
                searches.append((req.url.params["word"], req.url.params["sort"]))
            offsets.append(offset)
            following = f"{api}?word=test&offset={offset+1}" if offset < 2 else None
            return httpx.Response(200, json={"illusts": pages[offset], "next_url": following})
        self.mock_http(handler)
        output = self.cli("-d", "test", "--source", "pixiv", "--min-score", 1000, "--min-res", 256,
                          "--sort", "popular_desc", "--keep-original", "--mirror", "-y")
        self.assertIn("1000users入り", output)
        self.assertEqual(offsets, [0, 1, 2])
        self.assertEqual(len(refreshes), 2)
        self.assertCountEqual(images, ["/main.png", "/p0.png", "/p1.png"])
        records = available_records(self.config.dataset_dir / "pixiv_test")
        self.assertEqual(len(records), 3)
        self.assertTrue(all(r.score == 1000 and r.tags == {"general": ["blue_hair"], "artist": ["Painter"]}
                            for r in records))
        self.assertIn("遐蝶", self.cli("-s", "遐蝶", "--source", "pixiv", "--limit", 1))
        self.assertEqual(searches, [("test", "popular_desc"), ("遐蝶", "date_desc")])
        self.config.pixiv_refresh_token = ""
        self.assertIn("PIXIV_REFRESH_TOKEN", self.cli("-s", "tag", "--source", "pixiv", code=1))

    def test_pixiv_search_preserves_bookmark_query(self):
        query = "青 1000users入り"
        def handler(req):
            if req.url.host == "oauth.secure.pixiv.net":
                return httpx.Response(200, json={"access_token": "test", "expires_in": 3600})
            self.assertEqual(req.url.params["word"], query)
            if req.url.path.endswith("autocomplete"):
                return httpx.Response(200, json={"tags": [{"name": query}]})
            self.assertEqual(req.url.params["sort"], "popular_desc")
            return httpx.Response(200, json={"illusts": []})
        self.mock_http(handler)
        output = self.cli("-s", query, "--source", "pixiv", "--min-score", 500, "--sort", "popular_desc")
        self.assertNotIn("深度翻页", output)
        self.assertIn("--sort popular_desc", output)

    def test_legacy_danbooru(self):
        content = png()
        def handler(req):
            if req.url.path == "/autocomplete.json":
                return httpx.Response(200, json=[dict(type="tag", value="tag", category=0, post_count=1)])
            if req.url.path == "/counts/posts.json":
                return httpx.Response(200, json={"counts": {"posts": 1}})
            if req.url.host == "cdn.example":
                return httpx.Response(200, content=content)
            self.assertEqual(req.url.path, "/posts.json")
            item = dict(id=1, file_url="https://cdn.example/art.png", file_ext="png", file_size=len(content))
            return httpx.Response(200, json=[] if "page" in req.url.params else [item])
        self.mock_http(handler)
        self.assertIn("通用", self.cli("-s", "tag", "--limit", 1))
        self.cli("-d", "tag", "-y")
        self.assertTrue((self.config.dataset_dir / "tag" / "danbooru_1.webp").is_file())

    def test_import_preview_review_train_resume(self):
        source = self.root / "my art"
        source.mkdir()
        for i, color in enumerate(("red", "blue", "black")):
            (source / f"image {i}.png").write_bytes(png((300+i, 400+i), color))
        (source / "image 0.txt").write_text("1girl, Blue Hair, ,", encoding="utf-8-sig")
        (source / "image 1.txt").write_text("dress", encoding="utf-8")
        (source / "bad.jpg").write_bytes(b"bad")
        (source / ".hidden.png").write_bytes(png())
        result = self.cli("--import-dir", source)
        self.assertIn("导入 3 张，跳过损坏图 1 张，缺少 .txt 1 张", result)
        dataset = self.config.dataset_dir / "my_art"
        rows = available_records(dataset)
        self.assertEqual([r.id for r in rows], [1, 2, 3])
        self.assertEqual([(r.width, r.height) for r in rows], [(300, 400), (301, 401), (302, 402)])
        self.assertEqual(rows[2].tags, {})
        self.assertIn("1girl, blue hair", self.cli("-p", "my_art"))
        review = ReviewSession(dataset, rows, DedupResult(rows, {}, []), Curation(), self.root / "thumbs")
        self.assertEqual(review.image_path("local_1"), dataset / "image 0.png")
        self.assertEqual(len(review.page_data()["images"]), 3)

        models = AnimaModels(*(self.root / name for name in ("dit", "qwen", "vae")))
        with patch.object(training, "_locate_models", return_value=models), patch.object(training, "run_session", return_value=0) as launch:
            self.cli("-t", "my_art", "--batch-size", 2, "--name", "check", "-y")
            manifest = self.config.output_dir / "check" / "run.json"
            self.assertTrue(manifest.is_file())
            self.assertIsNone(launch.call_args.args[4])
            state = training.diffpipe.TrainingState("test", 200)
            with patch.object(training.diffpipe, "latest_training_state", return_value=state):
                self.cli("--resume", "check", "-y")
            self.assertEqual(launch.call_args.args[4], state)
        self.assertEqual((self.config.derived_dir / "my_art/anima/local_1.txt").read_text(), "1girl, blue hair")

        (dataset / "a.png").write_bytes(png())
        self.cli("--import-dir", dataset, "--output", dataset)
        self.assertEqual({r.file: r.id for r in available_records(dataset)}, {**{r.file: r.id for r in rows}, "a.png": 4})
        self.cli("--import-dir", dataset, "-t", "my_art", code=2)

    def test_import_normalizes_copies_and_filters_short_edge(self):
        source = self.root / "art"
        source.mkdir()
        transparent = Image.new("RGBA", (256, 270), (0, 0, 0, 0))
        transparent.putpixel((1, 0), (255, 0, 0, 128))
        transparent.save(source / "alpha.png")
        rgb = Image.new("RGB", (270, 256), "black")
        rgb.paste("white", (0, 0, 135, 256))
        exif = Image.Exif()
        exif[274] = 6
        rgb.save(source / "rotated.jpg", exif=exif)
        Image.new("CMYK", (256, 256)).save(source / "print.jpg")
        palette = Image.new("P", (256, 256))
        palette.save(source / "palette.png", transparency=0)
        (source / "small.png").write_bytes(png((300, 255)))
        dataset = self.config.dataset_dir / "art"
        result = self.cli("--import-dir", source, "--min-res", 256)
        self.assertIn("短边低于 256 像素，跳过 1 张", result)
        records = available_records(dataset)
        self.assertEqual(len(records), 4)
        self.assertFalse((dataset / "small.png").exists())
        for record in records:
            with Image.open(dataset / record.file) as im:
                self.assertEqual((im.format, im.mode), ("PNG", "RGB"))
                self.assertEqual(im.size, (record.width, record.height))
                if record.file.startswith("rotated"):
                    self.assertEqual(im.size, (256, 270))
                    self.assertEqual(im.getpixel((100, 20)), (255, 255, 255))
                    self.assertEqual(im.getpixel((100, 250)), (0, 0, 0))
                    self.assertNotIn(274, im.getexif())
                elif record.file == "alpha.png":
                    self.assertEqual(im.getpixel((0, 0)), (255, 255, 255))
                    self.assertEqual(im.getpixel((1, 0)), (255, 127, 127))
                elif record.file == "palette.png":
                    self.assertEqual(im.getpixel((0, 0)), (255, 255, 255))
        self.cli("--import-dir", source, "--min-res", 256)
        self.assertEqual(available_records(dataset), records)
        self.cli("--import-dir", source, "--output", source, "--min-res", 256)
        with Image.open(source / "alpha.png") as original:
            self.assertEqual(original.mode, "RGBA")
        rotated, = (r for r in available_records(source) if r.file == "rotated.jpg")
        self.assertEqual((rotated.width, rotated.height), (256, 270))

    def test_import_legacy_blank_lines_and_raw_caption(self):
        dataset = self.root / "captions"
        dataset.mkdir()
        (dataset / "old.png").write_bytes(png())
        (dataset / "old.txt").write_text("1girl, Blue Hair, score_7", encoding="utf-8")
        (dataset / "metadata.jsonl").write_text(
            '\n{"site":"local","id":9,"file":"old.png"}\n  \n', encoding="utf-8")
        caption = "score_7, A Girl looks up.\nHer eyes are BLUE!"
        simple = "A girl walks through the forest"
        for name, content in (("prose", caption), ("simple", simple)):
            (dataset / f"{name}.png").write_bytes(png())
            (dataset / f"{name}.txt").write_text(content, encoding="utf-8-sig")
        self.cli("--import-dir", dataset, "--output", dataset)
        old, prose, plain = available_records(dataset)
        self.assertEqual((old.id, old.raw_caption, old.tags), (9, "", {"general": ["1girl", "blue_hair", "score_7"]}))
        self.assertEqual(anima_caption(old), "1girl, blue hair, score_7")
        self.assertEqual((prose.raw_caption, prose.tags, plain.raw_caption), (caption, {}, simple))
        options = AnimaCaptionOptions(trigger="Trigger", prefix_tags=("style_A", "style_B"))
        self.assertEqual(anima_caption(prose, options), "Trigger, style_A, style_B, " + caption)
        self.assertEqual(anima_caption(plain), simple)

    def test_import_normalizes_previously_copied_png(self):
        source = self.root / "originals"
        dataset = self.root / "dataset"
        source.mkdir()
        dataset.mkdir()
        Image.new("RGBA", (256, 256)).save(source / "art.png")
        (dataset / "art.png").write_bytes((source / "art.png").read_bytes())
        (dataset / "metadata.jsonl").write_text('{"site":"local","id":7,"file":"art.png"}\n', encoding="utf-8")
        self.cli("--import-dir", source, "--output", dataset)
        record, = available_records(dataset)
        self.assertEqual(record.id, 7)
        with Image.open(dataset / record.file) as im:
            self.assertEqual((im.mode, im.getpixel((0, 0))), ("RGB", (255, 255, 255)))

    def test_cli_validation_and_presets(self):
        help_text = self.cli("--help")
        for option in ("--source", "--sort", "--min-score", "--min-res", "--keep-original", "--import-dir"):
            self.assertIn(option, help_text)
        for option, value in (("--source", "invalid"), ("--sort", "invalid"), ("--min-score", -1), ("--min-res", 255)):
            self.cli("-d", "tag", option, value, code=2)
        self.cli("--resume", "run", "--rank", 16, code=2)
        for name, warmup in (("default", 100), ("character", 80)):
            settings = load_preset(name).train
            check_settings(settings)
            self.assertEqual((settings.learning_rate, settings.warmup_steps, settings.caption_dropout),
                             (2e-5, warmup, 0.05))
