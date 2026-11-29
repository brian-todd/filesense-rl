"""Fake Open Images parquet files: a few captions covering most scenes, solid-color JPEGs."""

import io
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image

from filesense_rl.content.adapters.open_images import fetch

CAPTIONS = [
    "A bride and groom stand under an arch. Guests watch.",
    "A birthday cake with candles sits on a table. Kids lean in.",
    "Waves roll onto a sandy beach at sunset. A dog runs.",
    "A plate of pasta with basil. A fork rests beside it.",
    "A yellow race car on a track. The number 55 is on the door.",  # no scene
    "Two hikers walk a mountain trail. Pines line the path.",
    "A second wedding: the bride laughs. Confetti falls.",
]


def jpeg(color: int, size: tuple[int, int] = (1200, 800)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, (color, 80, 160)).save(out, format="JPEG")
    return out.getvalue()


def shard(path: Path, start: int) -> None:
    rows = [
        {
            "image": {"bytes": jpeg(40 * i), "path": None},
            "ImageId": f"{start + i:016x}",
            "OriginalURL": f"https://example.org/{start + i}.jpg",
            "Author": f"author {i}",
            "Title": "t",
            "caption": cap,
            "negatives": "",
        }
        for i, cap in enumerate(CAPTIONS)
    ]
    pq.write_table(pa.Table.from_pylist(rows), path)


def fake_fetch(root: Path, shards: int = 2, cap: int = 3) -> Path:
    """Run the real fetch over `shards` fake files into `root`; returns `root`."""

    def download(filename: str, dest: Path) -> Path:
        out = dest / Path(filename).name
        shard(out, 1000 * int(Path(filename).stem[1:]))
        return out

    fetch(root, [f"f{i}.parquet" for i in range(shards)], download=download, cap=cap,
          log=lambda _: None)  # fmt: skip
    return root
