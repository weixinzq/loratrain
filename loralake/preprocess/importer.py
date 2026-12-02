import filecmp
import json
import os
import re
import shutil
import stat
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageOps

from ..core.config import Config
from ..core.console import console
from ..core.dataset import METADATA_FILE, Record, dataset_name
from .tags import canonical_tag

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def prepare_image(image: Path, normalize: bool, min_res: int | None) -> tuple[int, int, Image.Image | None] | None:
    with Image.open(image) as im:
        orientation = im.getexif().get(274, 1)
        with ImageOps.exif_transpose(im) as upright:
            width, height = upright.size
            if min_res is not None and min(width, height) < min_res:
                return None
            transparent = upright.mode in ("RGBA", "LA", "PA") or "transparency" in upright.info
            if not normalize or (not transparent and upright.mode == "RGB" and orientation == 1):
                return width, height, None
            if transparent:
                rgba = upright.convert("RGBA")
                rgb = Image.new("RGB", upright.size, "white")
                rgb.paste(rgba, mask=rgba.getchannel("A"))
            else:
                rgb = upright.convert("RGB")
            rgb.info.clear()
    return width, height, rgb


def import_directory(src_dir: Path, output: Path | None, config: Config, min_res: int | None = None) -> int:
    dst = (output or config.dataset_dir / dataset_name(src_dir.resolve().name)).resolve()
    in_place = src_dir.resolve() == dst
    metadata = dst / METADATA_FILE
    records: dict[str, Record] = {}
    damaged = missing = imported = too_small = 0
    try:
        if metadata.exists():
            for line in metadata.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                record = Record.from_json(json.loads(line))
                if record.site != "local":
                    raise ValueError(f"{dst} 中已有其他来源的数据集，请另选 --output")
                records[record.file] = record
        next_id = max((r.id for r in records.values()), default=0) + 1
        dst.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dst) as temp:
            staging = Path(temp)
            copies: dict[Path, Path] = {}
            for image in sorted(src_dir.iterdir(), key=lambda p: p.name):
                if image.name.startswith(".") or image.suffix.lower() not in IMAGE_SUFFIXES or not image.is_file():
                    continue
                if os.name == "nt" and image.stat().st_file_attributes & stat.FILE_ATTRIBUTE_HIDDEN:
                    continue
                try:
                    prepared = prepare_image(image, not in_place, min_res)
                except (OSError, ValueError, Image.DecompressionBombError):
                    damaged += 1
                    if in_place:
                        records.pop(image.name, None)
                    continue
                if prepared is None:
                    too_small += 1
                    if in_place:
                        records.pop(image.name, None)
                    continue
                width, height, rgb = prepared
                ready = image
                if rgb is not None:
                    # 保留原扩展名以区分同名的 JPEG、WebP 等来源。
                    name = image.name if image.suffix.lower() == ".png" else image.name + ".png"
                    if name != image.name and (src_dir / name).exists():
                        raise ValueError(f"规范化后的文件名与源文件重名: {name}")
                    ready = staging / name
                    with rgb:
                        rgb.save(ready, "PNG")
                caption = image.with_suffix(".txt")
                files = [(ready, dst / ready.name)]
                tags = {}
                raw_caption = ""
                if caption.is_file():
                    content = caption.read_text(encoding="utf-8-sig")
                    words = content.split(",")
                    if (re.search(r"[.!?。！？]|\b(?:is|are|was|were|has|have)\b", content, re.I)
                            or any(len(phrase.split()) >= 5 for phrase in words)):
                        raw_caption = content
                    else:
                        tags["general"] = [canonical_tag(word) for word in words if word.strip()]
                    files.append((caption, (dst / ready.name).with_suffix(".txt")))
                else:
                    missing += 1
                if not in_place:
                    for source, target in files:
                        if target.exists():
                            if filecmp.cmp(source, target, shallow=False):
                                continue
                            if not (source == ready and ready != image and target.name == image.name
                                    and target.name in records and filecmp.cmp(image, target, shallow=False)):
                                raise ValueError(f"目标文件内容不同: {target}，请另选 --output 或在目标目录就地导入")
                        copies[target] = source
                if image.name != ready.name and image.name in records:
                    legacy = dst / image.name
                    if legacy.exists() and not filecmp.cmp(image, legacy, shallow=False):
                        raise ValueError(f"目标文件内容不同: {legacy}，请另选 --output 或在目标目录就地导入")
                previous = records.pop(image.name, None) or records.get(ready.name)
                record_id = previous.id if previous else next_id
                if previous is None:
                    next_id += 1
                records[ready.name] = Record("local", record_id, ready.name, width=width, height=height,
                                             tags=tags, raw_caption=raw_caption)
                imported += 1

            if imported or (in_place and metadata.exists() and (damaged or too_small)):
                for target, source in copies.items():
                    staged = staging / target.name
                    if source != staged:
                        shutil.copy2(source, staged)
                    os.replace(staged, target)
                manifest = staging / METADATA_FILE
                with manifest.open("w", encoding="utf-8") as f:
                    for record in sorted(records.values(), key=lambda r: r.id):
                        f.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
                os.replace(manifest, metadata)
    except (OSError, ValueError, KeyError, TypeError) as e:
        console.print(f"[red]导入失败: {e}")
        return 1
    console.print(f"导入 {imported} 张，跳过损坏图 {damaged} 张，缺少 .txt {missing} 张")
    if min_res is not None:
        console.print(f"短边低于 {min_res} 像素，跳过 {too_small} 张")
    if not imported:
        return 1
    if missing:
        console.print("[yellow]可用 WD14 或 llk --review 补标")
    console.print(f'数据集: {dst}\n整理: llk --review "{dst}"\n训练: llk -t "{dst}"')
    return 0
