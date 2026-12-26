"""Evidence-backed oracle policies for SFT trajectories (families G-M).

The plain oracle answers from the key at once, which in SFT would teach a model to state
what it can't see. These policies still know the key, and use it to choose what to look
at, but they claim only what the episode shows:

- a file's type, version, or sensitivity counts as shown if the metadata heuristic reads
  it from the name (`heuristic.guess_type`), or once the file is peeked; only files
  with a preview are peeked, and I needs each draft's TODOs to show (and none on the
  submitted version);
- a file's tie to an event (H, L's event type, M) counts as shown through
  `evidence.link`: by path or date from the listing, or by what this episode's peek
  shows (the resolver's text, a real photo's caption, or only the lines a page
  thumbnail draws; a photo thumbnail shows no text); untied files are left out (H) or
  left where they are (M);
- K first searches the paths (`find . -ipath`) for the request's most selective word that
  the file's path contains (in its name or a folder's); then it answers from a name only
  when exactly one file's name matches, peeks several matches apart, or peeks the found
  files whose names don't say what they are. With no word of the request in the file's
  path, or a match that isn't the file, there's nothing to go on;
- a new folder (M) is named for its event only if every word of the name, and each of
  the event's names in it whole, has shown up in the listing or a peek, and by the
  event's month otherwise; a file gets its title back only if its peek showed the title.
  M always peeks text.

`with_slip` adds one realistic mistake to an episode, for SFT to show recovering from
one: its first peek is first made wrongly (two paths at once, or a file's name without
its folder), the environment's error comes back, and the next call is the right peek.

When no word of K's request is in its file's path, the search finds nothing that helps,
so the episode peeks the files whose names don't say what they are, in the order a person
would check them (`_nameless`: Downloads, Desktop, Documents, then the rest), and answers
the file whose content is it. If the budget or those files run out first, it answers a
best guess at the folder (`Answer.guess`, for half credit; it may be wrong). The order
and the guess depend only on the listing, never on the key.

Peeks stay within the read budget (cheapest evidence first). Each step carries a short
templated rationale (`ToolCall.why`); `VOCAB` holds the templates' own words for the
leak check. `grounded_policy` returns None when the key can't be reached with evidence
at all (K's file is past the peek budget or another file's name matches the request, L's
key is ambiguous or its event type unshown, M has nothing to move).
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from filesense_rl.content.resolve import Resolver, peek_shows
from filesense_rl.env.agent import Action, Answer, Policy, ToolCall
from filesense_rl.env.tools import IMAGE_FLAG
from filesense_rl.render.listing import shell_escape
from filesense_rl.render.prompt import episode_messages
from filesense_rl.rewards.findability import terms
from filesense_rl.schema import (
    AnswerPayload,
    Event,
    FieldsPayload,
    FileSpec,
    GroupingPayload,
    ProbabilitiesPayload,
    StepResult,
    TreeSpec,
)
from filesense_rl.solvers.heuristic import PERSONAL, files_in, guess_type, mentioned
from filesense_rl.solvers.oracle import oracle_answer
from filesense_rl.solvers.organize import CATEGORY, group_plan, movable, plan_calls
from filesense_rl.tasks.build import TaskRecord
from filesense_rl.tasks.evidence import (
    READ_BUDGET,
    contains,
    describe,
    link,
    renamed,
    title,
    words,
)

# Rationale templates. Placeholders are filled with what the episode shows (names,
# paths, the instruction's own words); everything else must be in VOCAB.
NAME_SAYS = "The name {name} reads like {type}."
PEEK_TYPE = "The name {name} doesn't say what kind of document it is, so I'll peek at it."
CONTENT_SAYS = "Its content reads like {type}."
PEEK_TIE = "{name} has no clear tie to {event} in its name or date; I'll peek at it."
TIED = "These files tie to it by their names, dates, or content."
PEEK_NEWEST = (
    "The newest version is most likely the submitted one; I'll peek to check it's finished."
)
PEEK_NEXT = "{name} still has TODOs, so I'll check the next newest."
FINISHED = "{name} has no TODOs left, so it's the version that was submitted."
PEEK_PERSONAL = "{name}'s name doesn't say whether it holds personal details; I'll peek at it."
PERSONAL_FILES = (
    "These files hold personal, financial, or medical details, going by their names or content."
)
NAME_MATCHES = "{name} matches the request."
SEARCH = 'I\'ll search for paths that mention "{word}".'
PEEK_FOUND = (
    "No file name matches the request, so I'll peek at the {ext} files it found with "
    "unhelpful names."
)
PEEK_FOUND_ANY = (
    "No file name matches the request, so I'll peek at the files it found with unhelpful names."
)
PEEK_MATCHES = "Several file names match the request, so I'll peek to tell them apart."
PEEK_SEARCH_NEXT = "Not {name}; I'll try the next one."
FOUND = "{name} is the one, going by its content."
# K with no word of the request in its file's path (`_by_content`).
PEEK_NAMELESS = (
    "No file name matches the request, so I'll peek at the files whose names don't say "
    "what they are."
)
LAST_PEEK = "Not {name}, and that was my last peek."
NONE_LEFT = "Not {name}, and no other file's name leaves it open."
ALL_NAMED = "No file name matches the request, and every file's name says what it is."
BEST_FOLDER = "My best guess is {folder}, for half credit."
PEEK_WHAT = "{name}'s name doesn't say what it is; I'll peek at it."
FOLDER_IS = "Going by its files' names, dates, and content, that's what {folder} holds."
PEEK_EVENT = "{name} has no clear tie to an event in its name or date; I'll peek at it."
PEEK_TITLE = "{name} doesn't say what it is; I'll peek at it to give it a clear name."
MAKE_FOLDERS = "I'll make a folder for each group of related files."
GATHER = "These files belong together in {folder}."
RETITLE = "I'll name {name} after what it contains."
ORGANIZED = "Everything that belongs together now shares a folder, and the rest stays put."
# A demonstrated slip's fix (`with_slip`): the rationale of the corrected call, before
# the call's own.
FIX_TWO_PATHS = "peek takes one path at a time, so one file per call."
FIX_BARE_NAME = "No such file: paths start from the home folder, so it needs its folder too."

VOCAB: tuple[str, ...] = (
    NAME_SAYS, PEEK_TYPE, CONTENT_SAYS, PEEK_TIE, TIED, PEEK_NEWEST, PEEK_NEXT, FINISHED,
    PEEK_PERSONAL, PERSONAL_FILES, NAME_MATCHES, SEARCH, PEEK_FOUND, PEEK_FOUND_ANY, PEEK_MATCHES,
    PEEK_SEARCH_NEXT, FOUND, PEEK_NAMELESS, LAST_PEEK, NONE_LEFT, ALL_NAMED, BEST_FOLDER,
    PEEK_WHAT, FOLDER_IS, PEEK_EVENT, PEEK_TITLE, MAKE_FOLDERS, GATHER, RETITLE, ORGANIZED,
    FIX_TWO_PATHS, FIX_BARE_NAME,
    *CATEGORY.values(), "Other", "done", "the home folder",
    "find . -ipath",  # K's search command (its arguments count as said)
    "--image",  # a peek that asks for a thumbnail
    # The skeleton of the folder names M makes from `evidence.describe`.
    "trip to", "in", "work for", "taxes", "visit at", "project", "move from", "job at",
    "term at", "hobby", "buying the",
)  # fmt: skip

SEARCH_MAX = 40  # paths a K search may print, folders included
DOC_EXTS = (".pdf", ".docx", ".doc", ".txt", ".md", ".xlsx", ".pptx")  # what K asks for
LOOK_FIRST = ("Downloads", "Desktop", "Documents")  # where files with no real name land
ANSWER_CONFIDENCE = 0.9  # a type read from a name alone (names can mislead)


def _fill(template: str, **kw: str) -> str:
    return template.format(**kw)


def _a(label: str) -> str:
    """A doc type with its article ("an invoice", "a tax_form")."""
    return f"{'an' if label[0] in 'aeiou' else 'a'} {label}"


def _name(path: str) -> str:
    return shell_escape(posixpath.basename(path))


def _folder(path: str) -> str:
    return f"{shell_escape(path)}/" if path else "the home folder"


def _probs(options: list[str], best: str, p: float) -> str:
    rest = round((1 - p) / (len(options) - 1), 2)
    top = round(1 - rest * (len(options) - 1), 2)
    return "".join(f"{o} {top if o == best else rest:g}\n" for o in options)


def staged(first: list[ToolCall], rest: Callable[[list[StepResult]], list[Action]]) -> Policy:
    """Make the `first` calls, then the actions `rest` plans from their results (the last
    of them an answer)."""
    later: list[Action] = []

    def policy(steps: list[StepResult]) -> Action:
        i = len(steps)
        if i < len(first):
            return first[i]
        if not later:
            later.extend(rest(steps))
        j = i - len(first)
        return later[j] if j < len(later) else later[-1]

    return policy


def _peeks(paths: list[str], why: Callable[[int, str], str]) -> list[ToolCall]:
    return [ToolCall("peek", [p], why(i, p)) for i, p in enumerate(paths)]


# ------------------------------------------------------------------ G-L --


@dataclass
class _Ctx:
    """A task, and what a peek of each file would show in its episode."""

    r: TaskRecord
    resolver: Resolver
    image: bool  # peeks return thumbnails where a file can be drawn
    _seen: dict[str, str | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.by_path = {f.path: f for f in self.r.spec.files}
        self.events = {ev.id: ev for ev in self.r.spec.events}

    def shows(self, f: FileSpec) -> str | None:
        """The text a peek of `f` shows ("" for a photo thumbnail), None if no preview."""
        if f.path not in self._seen:
            self._seen[f.path] = peek_shows(self.resolver, self.r.spec, f, self.image)
        return self._seen[f.path]

    def peekable(self, path: str) -> bool:
        return self.shows(self.by_path[path]) is not None

    def event_of(self, path: str) -> Event:
        return self.events[self.by_path[path].hidden.event_id or ""]

    def link(self, path: str) -> str | None:
        """What ties `path` to its event in this episode (a peek shows what `shows` says)."""
        return link(self.r.spec, self.by_path[path], self.event_of(path), self.shows)


def _classify(c: _Ctx) -> Policy | None:
    p = c.r.key.typed_payload()
    assert isinstance(p, ProbabilitiesPayload)
    target = mentioned(c.r.spec, c.r.task.instruction, dirs=False)
    name = _name(target)
    guess = guess_type(target)
    if guess is not None and guess.value == p.answer:
        why = _fill(NAME_SAYS, name=name, type=_a(p.answer))
        return staged([], lambda _: [Answer(_probs(p.options, p.answer, ANSWER_CONFIDENCE), why)])
    if not c.peekable(target):
        return None  # nothing would show what it is
    peek = ToolCall("peek", [target], _fill(PEEK_TYPE, name=name))
    why = _fill(CONTENT_SAYS, type=_a(p.answer))
    return staged([peek], lambda _: [Answer(f"{p.answer} 1\n", why)])


def _link(c: _Ctx) -> Policy | None:
    p = c.r.key.typed_payload()
    assert isinstance(p, AnswerPayload)
    links = {a: c.link(a) for a in p.answer}
    shown = [a for a, k in links.items() if k in ("path", "date")]
    peek = sorted(a for a, k in links.items() if k == "content")[:READ_BUDGET]
    if not shown and not peek:
        return None
    event = describe(c.event_of(p.answer[0]))
    calls = _peeks(peek, lambda _i, a: _fill(PEEK_TIE, name=_name(a), event=event))
    answer = "".join(f"{a}\n" for a in sorted([*shown, *peek]))
    return staged(calls, lambda _: [Answer(answer, TIED)])


def _version(c: _Ctx) -> Policy | None:
    p = c.r.key.typed_payload()
    assert isinstance(p, ProbabilitiesPayload)
    newest = sorted(p.options, key=lambda o: (c.by_path[o].mtime, o), reverse=True)
    order = newest[: newest.index(p.answer) + 1]
    if len(order) > READ_BUDGET:
        return None
    # Each newer draft must show its TODOs, and the submitted one must show none.
    for o in order:
        text = c.shows(c.by_path[o])
        if text is None or ("[TODO" in text) == (o == p.answer):
            return None

    def why(i: int, _o: str) -> str:
        return PEEK_NEWEST if i == 0 else _fill(PEEK_NEXT, name=_name(order[i - 1]))

    done = _fill(FINISHED, name=_name(p.answer))
    return staged(_peeks(order, why), lambda _: [Answer(f"{p.answer} 1\n", done)])


def _sensitive(c: _Ctx) -> Policy | None:
    p = c.r.key.typed_payload()
    assert isinstance(p, AnswerPayload)
    shown = [a for a in p.answer if guess_type(a) in PERSONAL]
    peek = sorted(a for a in p.answer if a not in shown and c.peekable(a))[:READ_BUDGET]
    calls = _peeks(peek, lambda _i, a: _fill(PEEK_PERSONAL, name=_name(a)))
    answer = "".join(f"{a}\n" for a in sorted([*shown, *peek]))
    return staged(calls, lambda _: [Answer(answer, PERSONAL_FILES)])


def _search_word(c: _Ctx, target: str | None) -> str | None:
    """The request's word to search for: one that `target`'s path contains (its name or a
    folder's; any word if `target` is None), matching the fewest paths, and at most
    SEARCH_MAX of them."""
    ask = c.r.task.instruction.split('"', 2)[1].lower()
    paths = [f.path.lower() for f in c.r.spec.files] + [d.path.lower() for d in c.r.spec.dirs]
    best: tuple[int, int, str] | None = None
    for w in set(re.findall(r"[a-z0-9]+", ask)):
        if len(w) < 3 or (target is not None and w not in target.lower()):
            continue
        hits = sum(w in p for p in paths)  # what `find . -ipath '*w*'` prints
        if hits <= SEARCH_MAX and (best is None or (hits, -len(w), w) < best):
            best = (hits, -len(w), w)
    return best[2] if best else None


def _find(c: _Ctx) -> Policy | None:
    """Search the paths for a word of the request, then pick the file by its name, or by
    peeking the found files whose names don't say what they are. Nothing but the search
    and the listing points the way: if no word of the request is in the file's path,
    there's no example."""
    p = c.r.key.typed_payload()
    assert isinstance(p, AnswerPayload)
    target = p.answer[0]
    if not c.peekable(target):
        return None
    ask = words(c.r.task.instruction.split('"', 2)[1])
    named = sorted(f.path for f in c.r.spec.files if f" {ask} " in f" {words(f.path)} ")
    word = _search_word(c, target)
    if word is None:
        return None if named else _by_content(c, target)
    search = ToolCall("find", [".", "-ipath", f"*{word}*"], _fill(SEARCH, word=word))
    if named == [target]:
        matched = _fill(NAME_MATCHES, name=_name(target))
        return staged([search], lambda _: [Answer(f"{target}\n", matched)])
    ext = posixpath.splitext(target)[1]
    if named:
        if target not in named:
            return None  # another file's name matches; nothing shown points past it
        pool = [n for n in named if c.peekable(n)]
        first = PEEK_MATCHES
    else:
        pool = sorted(
            f.path
            for f in c.r.spec.files
            if word in f.path.lower()
            and posixpath.splitext(f.path)[1] == ext
            and (renamed(f) or f.path == target)
            and c.peekable(f.path)
        )
        first = _fill(PEEK_FOUND, ext=ext.lstrip(".")) if ext else PEEK_FOUND_ANY
    order = pool[: pool.index(target) + 1]
    if len(order) > READ_BUDGET:
        return None

    def why(i: int, _f: str) -> str:
        return first if i == 0 else _fill(PEEK_SEARCH_NEXT, name=_name(order[i - 1]))

    found = _fill(FOUND, name=_name(target))
    return staged([search, *_peeks(order, why)], lambda _: [Answer(f"{target}\n", found)])


def _nameless(c: _Ctx) -> list[str]:
    """Documents whose names don't say what they are, in the order a person would check
    them: Downloads, Desktop, Documents, then the rest, by path within each."""

    def rank(path: str) -> tuple[int, str]:
        top = path.split("/", 1)[0]
        return (LOOK_FIRST.index(top) if top in LOOK_FIRST else len(LOOK_FIRST), path)

    return sorted(
        (
            f.path
            for f in c.r.spec.files
            if posixpath.splitext(f.path)[1].lower() in DOC_EXTS
            and guess_type(f.path) is None
            and c.peekable(f.path)
        ),
        key=rank,
    )


def _busiest(c: _Ctx) -> str:
    """The folder most files land in: the fullest of LOOK_FIRST, else of the top folders."""
    tops = [f.path.split("/", 1)[0] for f in c.r.spec.files if "/" in f.path]
    first = [t for t in LOOK_FIRST if t in tops]
    return max(first or sorted(set(tops)), key=tops.count)


def _by_content(c: _Ctx, target: str) -> Policy | None:
    """K when no word of the request is in its file's path: the search (which can't find
    it), then peeks of the files whose names say nothing, up to the budget; the file whose
    content is it, or else a best guess at a folder (the next unchecked file's, or the
    fullest)."""
    word = _search_word(c, None)
    if word is None:
        return None
    search = ToolCall("find", [".", "-ipath", f"*{word}*"], _fill(SEARCH, word=word))
    pool = _nameless(c)
    order = pool[:READ_BUDGET]
    if target in order:
        order = order[: order.index(target) + 1]

    def why(i: int, _f: str) -> str:
        return PEEK_NAMELESS if i == 0 else _fill(PEEK_SEARCH_NEXT, name=_name(order[i - 1]))

    calls = [search, *_peeks(order, why)]
    if target in order:
        found = _fill(FOUND, name=_name(target))
        return staged(calls, lambda _: [Answer(f"{target}\n", found)])
    rest = pool[len(order) :]
    folder = posixpath.dirname(rest[0]) if rest else _busiest(c)
    if not folder:
        return None  # the next file sits at the top: no folder to name
    if not order:
        said = ALL_NAMED
    else:
        said = _fill(LAST_PEEK if rest else NONE_LEFT, name=_name(order[-1]))
    guess = f"{said} {_fill(BEST_FOLDER, folder=_folder(folder))}"
    return staged(calls, lambda _: [Answer(f"{folder}\n", guess, guess=True)])


L_PEEKS = 3  # files whose type the name hides, peeked to back up the folder's types


def _explain(c: _Ctx) -> Policy | None:
    if c.r.key.ambiguous:
        return None
    p = c.r.key.typed_payload()
    assert isinstance(p, FieldsPayload)
    folder = mentioned(c.r.spec, c.r.task.instruction, dirs=True)
    inside = files_in(c.r.spec, folder)
    calls: list[ToolCall] = []
    if p.event_type is not None:
        # The event type must show: some file of that kind of event tied to it by name or
        # date, or else by a peek.
        of_type = [
            f.path
            for f in inside
            if f.hidden.event_id in c.events and c.event_of(f.path).type == p.event_type
        ]
        kinds = {f: c.link(f) for f in of_type}
        if not any(k in ("path", "date") for k in kinds.values()):
            tie = sorted(f for f, k in kinds.items() if k == "content")
            if not tie:
                return None
            calls.append(ToolCall("peek", [tie[0]], _fill(PEEK_EVENT, name=_name(tie[0]))))
    main = set(p.doc_types)
    hidden = sorted(
        f.path
        for f in inside
        if f.hidden.doc_type in main
        and guess_type(f.path) != f.hidden.doc_type
        and c.peekable(f.path)
        and f.path not in {x.args[0] for x in calls}
    )[:L_PEEKS]
    calls += _peeks(hidden, lambda _i, f: _fill(PEEK_WHAT, name=_name(f)))
    why = _fill(FOLDER_IS, folder=_folder(folder))
    return staged(calls, lambda _: [Answer(oracle_answer(c.r.key), why)])


# -------------------------------------------------------------------- M --


def _month(ev: Event) -> str:
    return date(ev.start.year, ev.start.month, 1).strftime("%Y-%m")


def _organize(c: _Ctx) -> Policy | None:
    r, by_path = c.r, c.by_path
    payload = r.key.typed_payload()
    assert isinstance(payload, GroupingPayload)
    bundle_of = {p: b for b in payload.bundles for p in b}
    kinds = {p: c.link(p) for g in payload.groups for p in g}
    shown = {p for p, k in kinds.items() if k in ("path", "date")}
    to_tie = sorted(p for p, k in kinds.items() if k == "content")[:READ_BUDGET]
    retitle = sorted(
        p
        for p in shown
        if renamed(by_path[p])
        and title(by_path[p]) is not None
        and p not in bundle_of
        and c.peekable(p)
    )[: READ_BUDGET - len(to_tie)]
    calls = [
        *_peeks(to_tie, lambda _i, p: _fill(PEEK_EVENT, name=_name(p))),
        *_peeks(retitle, lambda _i, p: _fill(PEEK_TITLE, name=_name(p))),
    ]
    prompt = "\n".join(m["content"] for m in episode_messages(r.task, r.spec))
    keep = set(movable(r))

    def plan(steps: list[StepResult]) -> list[Action]:
        seen_text = prompt + "\n" + "\n".join(s.stdout for s in steps)
        seen = terms(seen_text)
        peeked = {s.argv[0]: s.stdout for s in steps if s.peeked}
        tied = shown | {p for p in to_tie if p in peeked}
        for b in payload.bundles:  # a bundle moves whole or not at all
            if tied & set(b):
                tied |= set(b)
        groups = [[p for p in g if p in tied and p in keep] for g in payload.groups]
        titles: dict[str, str] = {}
        for p in retitle:
            t = title(by_path[p])
            if t is not None and p in peeked and terms(t) <= terms(peeked[p]):
                titles[p] = t
        used: set[str] = set()

        def name_for(ev: Event) -> str:
            name = describe(ev).removeprefix("my ")
            # Every word shown, and each of the event's own names shown whole ("Spring
            # 2025", not "Spring" in one place and 2025 in another).
            phrases = [v for v in ev.attrs.values() if contains(name, v)]
            if not terms(name) <= seen or not all(contains(seen_text, v) for v in phrases):
                name = _month(ev)
            base, k = name, 2
            while f"{ev.type}/{name}" in used:
                name, k = f"{base} ({k})", k + 1
            used.add(f"{ev.type}/{name}")
            return name

        moves = group_plan(r, groups, name_for, titles)
        out: list[Action] = []
        for c in plan_calls(moves):
            if c.tool == "mkdir":
                why = MAKE_FOLDERS
            elif c.args[1] == "-t":
                why = _fill(GATHER, folder=_folder(c.args[2]))
            else:
                why = _fill(RETITLE, name=_name(c.args[-2]))
            out.append(ToolCall(c.tool, c.args, why))
        return [*out, Answer("done", ORGANIZED)]

    if not shown and not to_tie:
        return None
    return staged(calls, plan)


POLICIES: dict[str, Callable[[_Ctx], Policy | None]] = {
    "G": _classify,
    "H": _link,
    "I": _version,
    "J": _sensitive,
    "K": _find,
    "L": _explain,
    "M": _organize,
}


def _asking_for_thumbnails(policy: Policy) -> Policy:
    """`policy` with each peek asking for a thumbnail (`peek --image PATH`)."""

    def act(steps: list[StepResult]) -> Action:
        a = policy(steps)
        if isinstance(a, ToolCall) and a.tool == "peek":
            return ToolCall("peek", [IMAGE_FLAG, *a.args], a.why)
        return a

    return act


SLIPS = ("two paths", "bare name")


def _slip(call: ToolCall, kind: str, spec: TreeSpec, seen: str) -> ToolCall | None:
    """`call` (a peek) made wrongly, or None if this kind of slip doesn't fit it. A second
    path is a file in the same folder whose name the episode has shown (`seen`); a bare
    name must name nothing at the top of the home folder, so it fails as missing."""
    flag = call.args[:1] if call.args[:1] == [IMAGE_FLAG] else []
    path = call.args[len(flag)]
    folder, name = posixpath.split(path)
    if kind == "two paths":
        others = [f.path for f in spec.files if f.path != path
                  and posixpath.dirname(f.path) == folder
                  and posixpath.basename(f.path) in seen]  # fmt: skip
        if not others:
            return None
        args = [*flag, path, others[0]]
    else:
        taken = any(f.path == name or f.path.startswith(name + "/") for f in spec.files)
        if not folder or taken:
            return None
        args = [*flag, name]
    return ToolCall("peek", args, call.why, mistake=True)


def with_slip(policy: Policy, r: TaskRecord, kind: str) -> Policy:
    """`policy` (task `r`'s) with its first peek made wrongly first (`kind`: one of
    SLIPS), then made right, its rationale saying what went wrong. `policy` never sees
    the slip's step. If the slip doesn't fit the episode's first peek, nothing changes."""
    state: dict[str, Any] = {"at": None, "fix": None, "tried": False}
    prompt = "\n".join(m["content"] for m in episode_messages(r.task, r.spec))

    def act(steps: list[StepResult]) -> Action:
        at = state["at"]
        if state["fix"] is not None:
            fix, state["fix"] = state["fix"], None
            return fix
        a = policy(steps if at is None else steps[:at] + steps[at + 1 :])
        if state["tried"] or not (isinstance(a, ToolCall) and a.tool == "peek" and a.args):
            return a
        state["tried"] = True
        seen = "\n".join([prompt, *(s.stdout for s in steps)])
        bad = _slip(a, kind, r.spec, seen)
        if bad is None:
            return a
        fix = FIX_TWO_PATHS if kind == "two paths" else FIX_BARE_NAME
        state["at"] = len(steps)
        state["fix"] = ToolCall(a.tool, a.args, f"{fix} {a.why}" if a.why else fix)
        return bad

    return act


def grounded_policy(r: TaskRecord, resolver: Resolver, *, image: bool = False) -> Policy | None:
    """The evidence-backed policy for a tool-episode task, or None if the key can't be
    reached with evidence. With `image`, its peeks ask for thumbnails (`peek --image`,
    for `peek_render: choice`; M's never do, since its renames depend on peeked text).
    `resolver` must be the episode's, so the policy knows what each peek will show (a
    real photo's caption, or only a thumbnail)."""
    image = image and r.task.family != "M"
    policy = POLICIES[r.task.family](_Ctx(r, resolver, image))
    return _asking_for_thumbnails(policy) if policy is not None and image else policy
