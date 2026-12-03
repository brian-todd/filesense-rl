"""A metadata heuristic for content tasks (G-L): names, folders, and dates; no peeks.

It reads only what the model sees without peeking: the instruction and each file's path
and mtime (never labels, events, or content). It is the baseline a model has to beat by
peeking, and its score is recorded in DESIGN.md.
"""

from __future__ import annotations

import re
from collections import Counter

from filesense_rl.render.listing import shell_escape
from filesense_rl.schema import AnswerPayload, DocType, FileSpec, ProbabilitiesPayload, TreeSpec
from filesense_rl.tasks.build import TaskRecord
from filesense_rl.tasks.common import basename, extension
from filesense_rl.tasks.evidence import user_files, words

T = DocType
# Words in a path that suggest a type, most specific first.
TYPE_WORDS: tuple[tuple[DocType, str], ...] = (
    (T.SCREENSHOT, r"screenshot"),
    (T.BOARDING_PASS, r"boarding pass|ticket"),
    (T.PAY_STUB, r"pay ?stubs?"),
    (T.TAX_FORM, r"tax form|1099|w 2|1040"),
    (T.BUDGET, r"budget|tax organizer"),
    (T.CREDIT_CARD_STATEMENT, r"card|estatement"),
    (T.BANK_STATEMENT, r"statement|stmt"),
    (T.SCIENTIFIC_REPORT, r"lab report"),
    (T.MEDICAL_RECORD, r"visit summary|results|medical"),
    (T.QUESTIONNAIRE, r"questionnaire"),
    (T.CONTRACT, r"contract|agreement|policy"),
    (T.LEASE, r"lease"),
    (T.RESUME, r"resume|cv"),
    (T.RECEIPT, r"receipts?"),
    (T.INVOICE, r"invoice|bill|confirmation"),
    (T.FORM, r"warranty|form|claim"),
    (T.SPECIFICATION, r"manual|user guide|spec|syllabus"),
    (T.ADVERTISEMENT, r"brochure|flyer"),
    (T.PRESENTATION, r"slides|deck|quarterly update"),
    (T.MEMO, r"memo|performance review"),
    (T.ESSAY, r"essay"),
    (T.LETTER, r"letter|invitation"),
    (T.DATASET, r"guest list|data"),
    (T.ID_SCAN, r"passport|id scan|license"),
    (T.NOTES, r"notes|todo|ideas|itinerary|problem set|lecture"),
    (T.VIDEO, r"vid"),
    (T.PHOTO, r"img|dsc|pxl|photo"),
)
_TYPE_RES = tuple((t, re.compile(rf"\b({pat})\b")) for t, pat in TYPE_WORDS)
BY_EXT: dict[str, DocType] = {
    **dict.fromkeys(("jpg", "jpeg", "heic", "nef", "cr2", "arw", "dng"), T.PHOTO),
    "png": T.SCREENSHOT,
    **dict.fromkeys(("mp3", "m4a", "flac", "wav"), T.AUDIO_TRACK),
    **dict.fromkeys(("mp4", "mov"), T.VIDEO),
    **dict.fromkeys(("gpx", "csv"), T.DATASET),
    "xlsx": T.BUDGET,
    "pptx": T.PRESENTATION,
    **dict.fromkeys(("md", "txt"), T.NOTES),
    **dict.fromkeys(("docx", "odt"), T.ESSAY),
    "xmp": T.CONFIG,
}
# Types that usually hold personal data (what J asks for).
PERSONAL = frozenset(
    {
        T.TAX_FORM, T.CONTRACT, T.INVOICE, T.QUESTIONNAIRE, T.BOARDING_PASS, T.RECEIPT,
        T.MEDICAL_RECORD, T.LEASE, T.BUDGET, T.BANK_STATEMENT, T.CREDIT_CARD_STATEMENT,
        T.RESUME, T.PAY_STUB, T.MEMO, T.ID_SCAN,
    }
)  # fmt: skip
# Folder words that suggest what a folder is for (L).
EVENT_WORDS: tuple[tuple[str, str], ...] = (
    ("tax_year", r"tax(es)?"),
    ("school_term", r"school|fall|spring|summer|course"),
    ("freelance_client", r"clients?|business"),
    ("job", r"work|pay stubs"),
    ("medical", r"medical|health"),
    ("purchase", r"receipts|warranties"),
    ("move", r"housing|apartment"),
    ("trip", r"travel|trip|vacation"),
    ("celebration", r"events|party|birthday|wedding"),
    ("project", r"projects?|code|src"),
    ("hobby", r"music|running|cooking|hiking"),
)


def guess_type(path: str) -> DocType | None:
    """The type a path's name, then its folders, suggest; else its extension."""
    name = words(basename(path))
    folders = words(path.rsplit("/", 1)[0]) if "/" in path else ""
    for text in (name, folders):
        for t, pat in _TYPE_RES:
            if pat.search(text):
                if t == T.BANK_STATEMENT and re.search(r"\bcard\b", folders):
                    return T.CREDIT_CARD_STATEMENT  # filed under the card's name
                return t
    return BY_EXT.get((extension(basename(path)) or "").lower())


def mentioned(spec: TreeSpec, instruction: str, *, dirs: bool) -> str:
    paths = [d.path for d in spec.dirs] if dirs else [f.path for f in spec.files]
    hits = [p for p in paths if f" {shell_escape(p)}{'/' if dirs else ''}" in instruction]
    return max(hits, key=len)


def _probabilities(options: list[str], best: str | None) -> str:
    if best not in options:
        return "".join(f"{o} {1 / len(options):.4f}\n" for o in options)
    rest = 0.15 / (len(options) - 1)
    return "".join(f"{o} {0.85 if o == best else rest:.4f}\n" for o in options)


def files_in(spec: TreeSpec, folder: str) -> list[FileSpec]:
    return [f for f in user_files(spec) if f.path.startswith(folder + "/")]


_STOP = {
    "my", "trip", "to", "in", "the", "work", "for", "job", "at", "term", "taxes",
    "hobby", "project", "move", "from", "visit", "buying", "s",
}  # fmt: skip


def _event_phrases(name: str) -> list[str]:
    """Runs of distinctive words in an event's name ("my 2023 trip to New Orleans" ->
    ["new orleans"]); a bare year counts only when nothing else is left."""
    runs: list[list[str]] = [[]]
    for w in words(name).split():
        if w in _STOP:
            runs.append([])
        else:
            runs[-1].append(w)
    phrases = [" ".join(r) for r in runs if r]
    named = [p for p in phrases if not re.fullmatch(r"\d{4}", p)]
    return named or phrases


def heuristic_answer(r: TaskRecord) -> str:
    spec, family, text = r.spec, r.task.family, r.task.instruction
    payload = r.key.typed_payload()
    if family == "G":
        assert isinstance(payload, ProbabilitiesPayload)
        guess = guess_type(mentioned(spec, text, dirs=False))
        return _probabilities(payload.options, guess.value if guess else None)
    if family == "H":
        name = text.split("from ", 1)[1].split("?", 1)[0]
        phrases = _event_phrases(name)
        tax = "taxes" in words(name)
        hits = [
            f.path
            for f in user_files(spec)
            if any(f" {p} " in f" {words(f.path)} " for p in phrases)
            and (not tax or "tax" in words(f.path))
        ]
        return "".join(f"{p}\n" for p in hits)
    if family == "I":
        assert isinstance(payload, ProbabilitiesPayload)
        by_path = {f.path: f for f in spec.files}
        newest = max(payload.options, key=lambda p: by_path[p].mtime)
        return _probabilities(payload.options, newest)
    if family == "J":
        folder = mentioned(spec, text, dirs=True)
        hits = [f.path for f in files_in(spec, folder) if guess_type(f.path) in PERSONAL]
        return "".join(f"{p}\n" for p in hits)
    if family == "K":
        assert isinstance(payload, AnswerPayload)
        ask = words(text.split('"', 2)[1])
        want = set(ask.split())
        files = user_files(spec)
        exact = [f for f in files if f" {ask} " in f" {words(f.path)} "]
        if exact:
            return exact[0].path + "\n"
        best = max(files, key=lambda f: len(want & set(words(f.path).split())), default=None)
        return (best.path + "\n") if best else ""
    if family == "L":
        folder = mentioned(spec, text, dirs=True)
        inside = files_in(spec, folder)
        event = next(
            (e for e, pat in EVENT_WORDS if re.search(rf"\b({pat})\b", words(folder))), "none"
        )
        years = sorted(f.mtime.year for f in inside)
        types = Counter(t for f in inside if (t := guess_type(f.path)) is not None)
        main = [t.value for t, n in types.most_common() if n >= 0.2 * len(inside)]
        if not main and types:
            main = [types.most_common(1)[0][0].value]
        return f"event: {event}\nyears: {years[0]}-{years[-1]}\ntypes: {', '.join(main)}\n"
    raise ValueError(f"no heuristic for family {family!r}")
