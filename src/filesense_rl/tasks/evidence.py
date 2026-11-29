"""What a model can see about a file, for content inference tasks (families G-L).

The generator knows each file's labels; a task is only fair if the model could get there
from what it sees: the path, the listing's dates, and what `peek` shows. These helpers
describe events the way a user would, and decide whether a file's link to its event is
still visible after noise (a renamed file in Downloads with a reset mtime may have lost
every clue but its content).
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Callable
from datetime import date, timedelta
from typing import Literal

from filesense_rl.content.synthetic import render_text
from filesense_rl.schema import Event, FileSpec, TreeSpec

READ_BUDGET = 8  # peeks per content task (read_mode: sample)
# A date points at an event only if the event is short: a trip, a party, a move. A
# hobby or a job spans years, so a date inside it says nothing.
DATE_SPAN = timedelta(days=60)


def user_files(spec: TreeSpec) -> list[FileSpec]:
    """Files a user made or keeps: not symlinks, not protected (.ssh, .git)."""
    return [f for f in spec.files if not f.is_symlink and not f.hidden.protected]


def words(text: str) -> str:
    """Lowercase words separated by single spaces: "Hotel_confirmation-Lima" ->
    "hotel confirmation lima"."""
    return " ".join(re.sub(r"[\W_]+", " ", text.lower()).split())


def contains(haystack: str, needle: str) -> bool:
    """`needle`'s words appear, in order and whole, in `haystack`."""
    n = words(needle)
    return bool(n) and f" {n} " in f" {words(haystack)} "


def title(f: FileSpec) -> str | None:
    return f.content.facts.get("title") if f.content is not None else None


def renamed(f: FileSpec) -> bool:
    """The name no longer carries the words it was made from (noise renamed it)."""
    t = title(f)
    return t is not None and not contains(posixpath.basename(f.path), t)


def describe(ev: Event) -> str:
    """An event as its owner would name it ("my 2023 trip to Lima")."""
    a, year = ev.attrs, ev.start.year
    match ev.type:
        case "trip":
            return f"my {year} trip to {a['location']}"
        case "celebration":
            return f"{a['person']}'s {a['occasion']} in {year}"
        case "freelance_client":
            return f"my {a['service']} work for {a['client']}"
        case "tax_year":
            return f"my {a['year']} taxes"
        case "medical":
            return f"my {a['visit']} visit at {a['clinic']} in {year}"
        case "project":
            return f"my {a['name']} project"
        case "move":
            return f"my move from {a['origin']} to {a['to']}"
        case "job":
            return f"my job at {a['employer']}"
        case "school_term":
            return f"my {a['term']} term at {a['school']}"
        case "hobby":
            return f"my {a['hobby']} hobby"
        case "purchase":
            return f"buying the {a['item']} from {a['store']}"
    raise ValueError(f"no description for event type {ev.type!r}")


def event_words(ev: Event) -> list[str]:
    """Distinctive words that tie a file to `ev` when they show up in its path or content."""
    a = ev.attrs
    match ev.type:
        case "school_term":
            courses = [c.split("|")[0].strip() for c in a["courses"].split(";")]
            return [a["term"], a["school"], *courses]
        case "tax_year":
            return [f"{a['year']} tax", f"tax {a['year']}", f"taxes {a['year']}"]
        case "trip":
            return [a["location"]]
        case "celebration":
            return [a["person"]]
        case "freelance_client":
            return [a["client"]]
        case "medical":
            return [a["clinic"], a["visit"]]
        case "project":
            return [a["name"]]
        case "move":
            return [a["origin"], a["to"]]
        case "job":
            return [a["employer"]]
        case "hobby":
            return [a["hobby"]]
        case "purchase":
            return [a["item"], a["store"]]
    return []


_DATE = re.compile(r"\b(20\d\d)-(\d\d)-(\d\d)\b")


def _in_span(d: date, ev: Event) -> bool:
    if ev.end - ev.start > DATE_SPAN:
        return False
    return ev.start - timedelta(days=1) <= d <= ev.end + timedelta(days=1)


def _dates(text: str) -> list[date]:
    out = []
    for y, m, d in _DATE.findall(text):
        try:
            out.append(date(int(y), int(m), int(d)))
        except ValueError:
            continue
    return out


Link = Literal["path", "date", "content"]


def link(
    spec: TreeSpec,
    f: FileSpec,
    ev: Event,
    shows: Callable[[FileSpec], str | None] | None = None,
) -> Link | None:
    """What visibly ties `f` to `ev`, cheapest first: the event's words in its path, an
    mtime inside a short event's dates, or either one in what a peek shows; None if
    nothing does. `shows` gives what a peek shows (default: the synthetic rendering; an
    episode's resolver may show a real caption instead, or a thumbnail)."""
    clues = event_words(ev)
    if any(contains(f.path, w) for w in clues):
        return "path"
    if _in_span(f.mtime.date(), ev):
        return "date"
    if shows is not None:
        text = shows(f)
    else:
        text = render_text(spec, f) if f.content is not None else None
    if text is not None and (
        any(contains(text, w) for w in clues) or any(_in_span(d, ev) for d in _dates(text))
    ):
        return "content"
    return None


def tied(spec: TreeSpec, f: FileSpec, ev: Event) -> bool:
    return link(spec, f, ev) is not None
