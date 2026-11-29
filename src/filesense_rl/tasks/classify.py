"""Family G: what kind of document is this file? Answered with probabilities.

The options are the file's true type plus three distractors a file with its extension
could plausibly be, so the name and extension alone leave real doubt and a peek settles
it. Half the time the target is a file whose name noise has hidden (any type); otherwise
types are drawn evenly (photos would swamp everything). Every target has a preview.
"""

from __future__ import annotations

import random

from filesense_rl.render.listing import shell_escape
from filesense_rl.schema import AnswerKey, DocType, TreeSpec
from filesense_rl.tasks.common import Built, Template, basename, extension, protected_paths
from filesense_rl.tasks.evidence import renamed, user_files

T = DocType
_PDF = (
    T.INVOICE, T.RECEIPT, T.BOARDING_PASS, T.SPECIFICATION, T.CONTRACT, T.TAX_FORM,
    T.QUESTIONNAIRE, T.LETTER, T.BANK_STATEMENT, T.CREDIT_CARD_STATEMENT, T.PAY_STUB,
    T.RESUME, T.ADVERTISEMENT, T.PRESENTATION, T.MEDICAL_RECORD, T.FORM, T.LEASE,
)  # fmt: skip
_DOC = (T.ESSAY, T.NOTES, T.MEMO, T.LETTER, T.RESUME, T.SCIENTIFIC_REPORT, T.CONTRACT)
_TEXT = (T.NOTES, T.ESSAY, T.LETTER, T.MEMO, T.SPECIFICATION)
_IMAGE = (T.PHOTO, T.SCREENSHOT, T.ID_SCAN, T.RECEIPT)
_SHEET = (T.BUDGET, T.DATASET, T.INVOICE)
_MEDIA = (T.AUDIO_TRACK, T.VIDEO, T.PHOTO)
# Types a file with each extension could plausibly be.
BY_EXTENSION: dict[str, tuple[DocType, ...]] = {
    "pdf": _PDF,
    **dict.fromkeys(("docx", "odt", "doc", "rtf"), _DOC),
    **dict.fromkeys(("md", "txt"), _TEXT),
    **dict.fromkeys(("jpg", "jpeg", "heic", "png", "nef", "cr2", "arw", "dng"), _IMAGE),
    **dict.fromkeys(("xlsx", "csv", "ods"), _SHEET),
    **dict.fromkeys(("mp3", "m4a", "flac", "wav", "mp4", "mov"), _MEDIA),
    "pptx": (T.PRESENTATION, T.SPECIFICATION, T.MEMO),
    "gpx": (T.DATASET, T.NOTES),
}
FILLER = (T.NOTES, T.LETTER, T.INVOICE, T.FORM, T.DATASET, T.PHOTO)  # when an extension has few
N_OPTIONS = 4


def options_for(true: DocType, ext: str | None, rng: random.Random) -> list[str]:
    pool = [t for t in BY_EXTENSION.get((ext or "").lower(), ()) if t != true]
    distractors = rng.sample(pool, min(len(pool), N_OPTIONS - 1))
    filler = [t for t in FILLER if t != true and t not in distractors]
    distractors += rng.sample(filler, N_OPTIONS - 1 - len(distractors))
    options = [true.value, *(t.value for t in distractors)]
    rng.shuffle(options)
    return options


def classify(spec: TreeSpec, rng: random.Random) -> Built | None:
    files = [f for f in user_files(spec) if f.content is not None and not f.hidden.deletable]
    by_type: dict[DocType, list] = {}
    for f in files:
        by_type.setdefault(f.hidden.doc_type, []).append(f)
    if not by_type:
        return None
    hidden = [f for f in files if renamed(f)]
    if hidden and rng.random() < 0.5:
        f = rng.choice(hidden)
    else:
        f = rng.choice(by_type[rng.choice(sorted(by_type))])
    doc_type = f.hidden.doc_type
    options = options_for(doc_type, extension(basename(f.path)), rng)
    instruction = (
        f"What kind of document is {shell_escape(f.path)}? Give a probability for each of "
        f"these types, one per line (like `{options[0]} 0.6`): {', '.join(options)}."
    )
    key = AnswerKey.model_validate(
        {
            "kind": "probabilities",
            "payload": {"options": options, "answer": doc_type.value, "answer_type": "label"},
            "protected_paths": protected_paths(spec),
            "allowed_roots": [],
        }
    )
    difficulty = {"files": len(spec.files), "renamed": float(renamed(f))}
    return Built("classify", instruction, key, difficulty)


TEMPLATES: list[Template] = [classify]
