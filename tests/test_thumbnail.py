"""Thumbnails and lazy resolution: fixed-size pages, cached by hash, drawn only on request."""

import io

from PIL import Image

from filesense_rl.content.resolve import Content
from filesense_rl.content.thumbnail import PAGE, ThumbStore, page_png
from filesense_rl.emit.life import PRESETS, life_tree
from filesense_rl.schema import DocType


def test_pages_are_fixed_size_and_deterministic() -> None:
    long = "STATEMENT\n" + "\n".join(f"line {i} " * 20 for i in range(80))
    for text in ("INVOICE\nAmount due: $10.00\n", long, "x"):
        png = page_png(text)
        img = Image.open(io.BytesIO(png))
        assert img.size == PAGE
        assert png == page_png(text)
    assert page_png("a") != page_png("b")


def test_store_writes_once_by_hash(tmp_path) -> None:
    store = ThumbStore(tmp_path)
    png = page_png("hello")
    sha = store.put(png)
    assert store.put(png) == sha
    assert store.get(sha) == png
    assert [p.name for p in store.root.rglob("*")] == [sha[:2], f"{sha}.png"]


def test_resolve_draws_only_when_asked_and_drawable(tmp_path) -> None:
    resolve = Content(tmp_path)  # no photos fetched: photos fall back to text
    spec = life_tree(3, PRESETS["small"])
    drawn = text_only = 0
    for f in spec.files:
        if f.content is None:
            assert resolve(spec, f, image=True) is None
            continue
        plain = resolve(spec, f, image=False)
        assert plain is not None
        assert plain.image is None
        pic = resolve(spec, f, image=True)
        assert pic is not None
        assert pic.text == plain.text
        if f.hidden.doc_type in (DocType.PHOTO, DocType.AUDIO_TRACK, DocType.VIDEO):
            assert pic.image is None
            text_only += 1
        else:
            assert pic.image is not None
            drawn += 1
    assert drawn > 0
    assert text_only > 0


def test_unknown_sources_have_no_preview(tmp_path) -> None:
    resolve = Content(tmp_path)
    spec = life_tree(3, PRESETS["small"])
    f = next(f for f in spec.files if f.content is not None)
    assert f.content is not None
    other = f.model_copy(update={"content": f.content.model_copy(update={"source": "cord"})})
    assert resolve(spec, other, image=False) is None
