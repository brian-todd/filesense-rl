"""Which files get content, and the pointer each one gets when it is made.

Pointers are set by the generator at creation, like labels. Until a real source is wired
in for a type, every pointer names the `synthetic` source, which renders content from
the file's labels, its event, and its pointer's facts. The key is the file's creation
index within its tree, so it stays put when noise or the model renames the file.
"""

from __future__ import annotations

from filesense_rl.schema import ContentPointer, DocType

# Nothing to preview: code, config, logs, installers, and archives.
NO_PREVIEW = frozenset(
    {DocType.SOURCE_CODE, DocType.CONFIG, DocType.LOG, DocType.INSTALLER, DocType.ARCHIVE}
)
# Synthetic content can describe these but not draw them; real sources add images.
TEXT_ONLY = frozenset({DocType.PHOTO, DocType.SCREENSHOT, DocType.VIDEO, DocType.AUDIO_TRACK})


def pointer(doc_type: DocType, key: str, facts: dict[str, str]) -> ContentPointer | None:
    """The synthetic pointer for a new file of `doc_type`, or None if it has no preview."""
    if doc_type in NO_PREVIEW:
        return None
    render = "text" if doc_type in TEXT_ONLY else "both"
    return ContentPointer(source="synthetic", key=key, render=render, facts=dict(facts))
