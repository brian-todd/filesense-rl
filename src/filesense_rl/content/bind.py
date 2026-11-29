"""Which files get content, and the pointer each one gets when it is made.

Pointers are set by the generator at creation, like labels. Photos the generator gave a
scene (facts["scene"], one of open_images.SCENE_NAMES) point at Open Images with key
"scene:index"; everything else names the `synthetic` source, which renders content from
the file's labels, its event, and its pointer's facts. The index is the file's creation
order within its tree, so it stays put when noise or the model renames the file.
"""

from __future__ import annotations

from filesense_rl.content.adapters.open_images import SCENE_NAMES
from filesense_rl.schema import ContentPointer, DocType

# Nothing to preview: code, config, logs, installers, and archives.
NO_PREVIEW = frozenset(
    {DocType.SOURCE_CODE, DocType.CONFIG, DocType.LOG, DocType.INSTALLER, DocType.ARCHIVE}
)
# Synthetic content can describe these but not draw them; real sources add images.
TEXT_ONLY = frozenset({DocType.PHOTO, DocType.SCREENSHOT, DocType.VIDEO, DocType.AUDIO_TRACK})


def pointer(doc_type: DocType, key: str, facts: dict[str, str]) -> ContentPointer | None:
    """The pointer for a new file of `doc_type`, or None if it has no preview."""
    if doc_type in NO_PREVIEW:
        return None
    if doc_type == DocType.PHOTO and "scene" in facts:
        scene = facts["scene"]
        if scene not in SCENE_NAMES:
            raise ValueError(f"unknown photo scene {scene!r}")
        rest = {k: v for k, v in facts.items() if k != "scene"}
        return ContentPointer(source="open_images", key=f"{scene}:{key}", render="both", facts=rest)
    render = "text" if doc_type in TEXT_ONLY else "both"
    return ContentPointer(source="synthetic", key=key, render=render, facts=dict(facts))
