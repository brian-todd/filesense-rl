"""Thumbnails and lazy resolution: fixed-size pages, cached by hash, drawn only on request."""

import io

from PIL import Image

from filesense_rl.content.resolve import Content, peek_shows
from filesense_rl.content.thumbnail import PAGE, ThumbStore, page_png, page_text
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


def test_page_text_is_what_fits_on_the_page() -> None:
    short = "HEADING\nline one\nline two\n"
    assert page_text(short) == short
    long = "HEADING\n" + "".join(f"line {i}\n" for i in range(200))
    shown = page_text(long)
    assert shown.startswith("HEADING\nline 0\n")
    assert "line 199" not in shown  # ran off the page
    assert page_png(long) == page_png(shown)  # the drawing is exactly the lines shown


def test_peek_shows_what_the_episode_shows(tmp_path) -> None:
    from .photos import fake_fetch

    spec = life_tree(3, PRESETS["small"])
    plain = Content(tmp_path / "none")  # no photos fetched
    real = Content(fake_fetch(tmp_path / "photos"))
    doc = next(
        f for f in spec.files
        if f.content is not None and f.content.source == "synthetic"
        and f.content.render in ("image", "both")
    )  # fmt: skip
    text = plain(spec, doc, False)
    assert text is not None
    assert peek_shows(plain, spec, doc, False) == text.text
    assert peek_shows(plain, spec, doc, True) == page_text(text.text)
    assert peek_shows(plain, spec, next(f for f in spec.files if f.content is None), True) is None
    photos = [f for f in spec.files if f.content is not None and f.content.source == "open_images"]
    fetched = [f for f in photos if (p := real(spec, f, True)) is not None and p.image]
    assert fetched, "fake photos should cover some of the tree's photos"
    f = fetched[0]
    assert peek_shows(real, spec, f, True) == ""  # a photo thumbnail shows no text
    shown = peek_shows(real, spec, f, False)
    assert shown is not None
    assert "Scene:" in shown
    preview = real(spec, f, False)
    assert preview is not None
    assert shown == preview.text  # the real caption, not the synthetic scene
