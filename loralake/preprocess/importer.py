import filecmp
import json
import os
import shutil
import stat
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from ..core.config import Config
from ..core.console import console
from ..core.dataset import METADATA_FILE, Record, dataset_name
from .tags import canonical_tag

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


def import_directory(src_dir: Path, output: Path | None, config: Config) -> int:
    dst = (output or config.dataset_dir / dataset_name(src_dir.resolve().name)).resolve()
    in_place = src_dir.resolve() == dst
    metadata = dst / METADATA_FILE
    records: dict[str, Record] = {}
    damaged = missing = imported = 0
    copies: list[Path] = []
    try:
        if metadata.exists():
            for line in metadata.read_text(encoding="utf-8").splitlines():
                record = Record.from_json(json.loads(line))
                if record.site != "local":
                    raise ValueError(f"{dst} 中已有其他来源的数据集，请另选 --output")
                records[record.file] = record
        next_id = max((r.id for r in records.values()), default=0) + 1
        for image in sorted(src_dir.iterdir(), key=lambda p: p.name):
            if image.name.startswith(".") or image.suffix.lower() not in IMAGE_SUFFIXES or not image.is_file():
                continue
            if os.name == "nt" and image.stat().st_file_attributes & stat.FILE_ATTRIBUTE_HIDDEN:
                continue
            try:
                with Image.open(image) as im:
                    im.load()
                    width, height = im.size
            except (OSError, ValueError, Image.DecompressionBombError):
                damaged += 1
                if in_place:
                    records.pop(image.name, None)
                continue
            caption = image.with_suffix(".txt")
            files = [image]
            tags = {}
            if caption.is_file():
                words = caption.read_text(encoding="utf-8-sig").split(",")
                tags["general"] = [canonical_tag(word) for word in words if word.strip()]
                files.append(caption)
            else:
                missing += 1
            if not in_place:
                for source in files:
                    target = dst / source.name
                    if not target.exists():
                        copies.append(source)
                    elif not filecmp.cmp(source, target, shallow=False):
                        raise ValueError(f"目标文件内容不同: {target}，请另选 --output 或在目标目录就地导入")
            previous = records.get(image.name)
            record_id = previous.id if previous else next_id
            if previous is None:
                next_id += 1
            records[image.name] = Record("local", record_id, image.name, width=width, height=height, tags=tags)
            imported += 1

        if imported or (in_place and metadata.exists() and damaged):
            dst.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=dst) as temp:
                staging = Path(temp)
                for source in dict.fromkeys(copies):
                    staged = staging / source.name
                    shutil.copy2(source, staged)
                    os.replace(staged, dst / source.name)
                manifest = staging / METADATA_FILE
                with manifest.open("w", encoding="utf-8") as f:
                    for record in sorted(records.values(), key=lambda r: r.id):
                        f.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")
                os.replace(manifest, metadata)
    except (OSError, ValueError, KeyError, TypeError) as e:
        console.print(f"[red]导入失败: {e}")
        return 1
    console.print(f"导入 {imported} 张，跳过损坏图 {damaged} 张，缺少 .txt {missing} 张")
    if not imported:
        return 1
    if missing:
        console.print("[yellow]可用 WD14 或 llk --review 补标")
    console.print(f'数据集: {dst}\n整理: llk --review "{dst}"\n训练: llk -t "{dst}"')
    return 0
