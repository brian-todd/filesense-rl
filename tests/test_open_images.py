"""Open Images photos: fetch into the cache root, index by scene, resolve "scene:k" keys."""

import io
import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from PIL import Image

from filesense_rl.content.adapters import open_images
from filesense_rl.content.adapters.open_images import fetch, opening, photo, scene_of
from filesense_rl.content.resolve import Content
from filesense_rl.content.thumbnail import ThumbStore
from filesense_rl.emit.life import PRESETS, life_tree

CAPTIONS = [
    "A bride and groom stand under an arch. Guests watch.",
    "A birthday cake with candles sits on a table. Kids lean in.",
    "Waves roll onto a sandy beach at sunset. A dog runs.",
    "A plate of pasta with basil. A fork rests beside it.",
    "A yellow race car on a track. The number 55 is on the door.",  # no scene
    "Two hikers walk a mountain trail. Pines line the path.",
    "A second wedding: the bride laughs. Confetti falls.",
]


def _jpeg(color: int, size: tuple[int, int] = (1200, 800)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, (color, 80, 160)).save(out, format="JPEG")
    return out.getvalue()


def _shard(path: Path, start: int) -> None:
    rows = [
        {
            "image": {"bytes": _jpeg(40 * i), "path": None},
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


@pytest.fixture
def fetched(tmp_path: Path) -> Path:
    src = tmp_path / "hub"
    src.mkdir()
    for i in range(2):
        _shard(src / f"f{i}.parquet", 1000 * i)

    def download(filename: str, dest: Path) -> Path:
        out = dest / filename
        out.write_bytes((src / filename).read_bytes())
        return out

    root = tmp_path / "cache"
    kept = fetch(root, ["f0.parquet", "f1.parquet"], download=download, cap=3, log=lambda _: None)
    assert kept["wedding"] == 3  # two per shard, capped
    assert kept["beach"] == 2
    return root


def test_scenes_and_openings() -> None:
    assert scene_of(CAPTIONS[0]) == "wedding"
    assert scene_of(CAPTIONS[1]) == "party"
    assert scene_of(CAPTIONS[4]) is None
    assert scene_of("A green light trail swirls by a staircase.") is None
    assert scene_of("A food truck is parked on a street.") == "city"
    assert scene_of("A dirt trail winds up a hill.") == "mountain"
    assert scene_of("A mountain bike leans on a rock.") is None
    assert scene_of("A cat sits by a bowl. Cat food is spilled.") is None
    assert opening("One. Two. Three.") == "One. Two."
    assert len(opening("word " * 200)) == 300


def test_fetch_keeps_thumbnails_and_index_only(fetched: Path) -> None:
    base = fetched / "open_images"
    assert [p.name for p in base.iterdir()] == ["index.json"]  # downloads gone
    index = json.loads((base / "index.json").read_text())
    assert index["revision"] == open_images.REVISION
    store = ThumbStore(fetched)
    shas = []
    for entries in index["photos"].values():
        assert [e["id"] for e in entries] == sorted(e["id"] for e in entries)
        for e in entries:
            img = Image.open(io.BytesIO(store.get(e["sha"])))
            assert max(img.size) == open_images.THUMB
            assert e["author"]
            assert e["url"].startswith("https://")
            shas.append(e["sha"])
    assert sorted(p.stem for p in store.root.rglob("*.jpg")) == sorted(set(shas))


def test_photo_peeks_reuse_the_fetched_file(fetched: Path) -> None:
    pic = photo(fetched, "beach:0")
    assert pic is not None
    before = sorted(ThumbStore(fetched).root.rglob("*"))
    assert ThumbStore(fetched).put(pic.jpeg()) == pic.sha  # same file, no copy
    assert sorted(ThumbStore(fetched).root.rglob("*")) == before


def test_refetch_drops_the_last_fetchs_photos(fetched: Path, tmp_path: Path) -> None:
    def download(filename: str, dest: Path) -> Path:
        out = dest / filename
        _shard(out, 5000)  # different ImageIds, same images
        return out

    store = ThumbStore(fetched)
    old = {p.name for p in store.root.rglob("*.jpg")}
    fetch(fetched, ["g.parquet"], download=download, cap=1, log=lambda _: None)
    new = {p.name for p in store.root.rglob("*.jpg")}
    assert len(old) == 6  # six matching captions (both shards share images)
    assert len(new) == 5  # one per scene: the second wedding photo is gone


def test_keys_resolve_by_scene_and_wrap(fetched: Path) -> None:
    a = photo(fetched, "beach:0")
    assert a is not None
    assert photo(fetched, "beach:2") == a  # k wraps around the pool
    assert photo(fetched, "beach:1") != a
    assert photo(fetched, "room:5") is None  # nothing kept for this scene
    assert photo(fetched / "elsewhere", "beach:0") is None  # not fetched


def test_photo_peeks_show_the_real_caption_and_thumbnail(fetched: Path, tmp_path: Path) -> None:
    spec = life_tree(2, PRESETS["full"])
    pics = [f for f in spec.files if f.content and f.content.source == "open_images"]
    assert pics
    have, offline = Content(fetched), Content(tmp_path / "empty")
    shown = 0
    for f in pics[:50]:
        assert f.content is not None
        fallback = offline(spec, f, True)
        assert fallback is not None
        assert fallback.image is None
        pic = photo(fetched, f.content.key)
        got = have(spec, f, True)
        assert got is not None
        if pic is None:
            assert got == fallback
            continue
        assert f"Scene: {pic.caption}" in got.text
        assert got.image == pic.jpeg()
        assert have(spec, f, False) == type(got)(got.text, None)
        shown += 1
    assert shown > 0


def test_cli_fetch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys) -> None:
    from filesense_rl.cli import main

    def download(filename: str, dest: Path) -> Path:
        assert filename == "data/train_0-00000-of-00100.parquet"
        out = dest / "shard.parquet"
        _shard(out, 0)
        return out

    monkeypatch.setattr(open_images, "_download", download)
    assert main(["content", "fetch", "photos", "--files", "1", "--root", str(tmp_path)]) == 0
    assert "kept 6 photos" in capsys.readouterr().out
    assert photo(tmp_path, "party:0") is not None
