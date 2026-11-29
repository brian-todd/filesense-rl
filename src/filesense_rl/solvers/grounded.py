"""Evidence-backed oracle policies for SFT trajectories (families G-M).

The plain oracle answers from the key at once, which in SFT would teach a model to state
what it can't see. These policies still know the key, and use it to choose what to look
at, but they claim only what the episode shows:

- a file's type, version, or sensitivity counts as shown if the metadata heuristic reads
  it from the name (`heuristic.guess_type`), or once the file is peeked;
- a file's tie to an event (H, M) counts as shown through `evidence.link`: by path or
  date from the listing, or by content once peeked; untied files are left out (H) or
  left where they are (M);
- a new folder (M) is named for its event only if every word of the name, and each of
  the event's names in it whole, has shown up in the listing or a peek, and by the
  event's month otherwise; a file gets its title
  back only if its peek showed the title.

Peeks stay within the read budget (cheapest evidence first). Each step carries a short
templated rationale (`ToolCall.why`); `VOCAB` holds the templates' own words for the
leak check. `grounded_policy` returns None when the key can't be reached with evidence
at all (K's file is past the peek budget, L's key is ambiguous, M has nothing to move).
"""

from __future__ import annotations

import posixpath
from collections.abc import Callable
from datetime import date

from filesense_rl.env.agent import Action, Answer, Policy, ToolCall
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
PEEK_SEARCH = (
    "No file name matches the request, so I'll peek at the {ext} files in {folder} with "
    "unhelpful names."
)
PEEK_SEARCH_NEXT = "Not {name}; I'll try the next one."
FOUND = "{name} is the one, going by its content."
PEEK_WHAT = "{name}'s name doesn't say what it is; I'll peek at it."
FOLDER_IS = "Going by its files' names, dates, and content, that's what {folder} holds."
PEEK_EVENT = "{name} has no clear tie to an event in its name or date; I'll peek at it."
PEEK_TITLE = "{name} doesn't say what it is; I'll peek at it to give it a clear name."
MAKE_FOLDERS = "I'll make a folder for each group of related files."
GATHER = "These files belong together in {folder}."
RETITLE = "I'll name {name} after what it contains."
ORGANIZED = "Everything that belongs together now shares a folder, and the rest stays put."

VOCAB: tuple[str, ...] = (
    NAME_SAYS, PEEK_TYPE, CONTENT_SAYS, PEEK_TIE, TIED, PEEK_NEWEST, PEEK_NEXT, FINISHED,
    PEEK_PERSONAL, PERSONAL_FILES, NAME_MATCHES, PEEK_SEARCH, PEEK_SEARCH_NEXT, FOUND,
    PEEK_WHAT, FOLDER_IS, PEEK_EVENT, PEEK_TITLE, MAKE_FOLDERS, GATHER, RETITLE, ORGANIZED,
    *CATEGORY.values(), "Other", "done", "the home folder",
)  # fmt: skip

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


def _classify(r: TaskRecord) -> Policy:
    p = r.key.typed_payload()
    assert isinstance(p, ProbabilitiesPayload)
    target = mentioned(r.spec, r.task.instruction, dirs=False)
    name = _name(target)
    guess = guess_type(target)
    if guess is not None and guess.value == p.answer:
        why = _fill(NAME_SAYS, name=name, type=_a(p.answer))
        return staged([], lambda _: [Answer(_probs(p.options, p.answer, ANSWER_CONFIDENCE), why)])
    peek = ToolCall("peek", [target], _fill(PEEK_TYPE, name=name))
    why = _fill(CONTENT_SAYS, type=_a(p.answer))
    return staged([peek], lambda _: [Answer(f"{p.answer} 1\n", why)])


def _link(r: TaskRecord) -> Policy | None:
    p = r.key.typed_payload()
    assert isinstance(p, AnswerPayload)
    by_path = {f.path: f for f in r.spec.files}
    events = {ev.id: ev for ev in r.spec.events}
    ev = events[by_path[p.answer[0]].hidden.event_id or ""]
    links = {a: link(r.spec, by_path[a], ev) for a in p.answer}
    shown = [a for a, k in links.items() if k in ("path", "date")]
    peek = sorted(a for a, k in links.items() if k == "content")[:READ_BUDGET]
    if not shown and not peek:
        return None
    event = describe(ev)
    calls = _peeks(peek, lambda _i, a: _fill(PEEK_TIE, name=_name(a), event=event))
    answer = "".join(f"{a}\n" for a in sorted([*shown, *peek]))
    return staged(calls, lambda _: [Answer(answer, TIED)])


def _version(r: TaskRecord) -> Policy | None:
    p = r.key.typed_payload()
    assert isinstance(p, ProbabilitiesPayload)
    by_path = {f.path: f for f in r.spec.files}
    newest = sorted(p.options, key=lambda o: (by_path[o].mtime, o), reverse=True)
    order = newest[: newest.index(p.answer) + 1]
    if len(order) > READ_BUDGET:
        return None

    def why(i: int, _o: str) -> str:
        return PEEK_NEWEST if i == 0 else _fill(PEEK_NEXT, name=_name(order[i - 1]))

    done = _fill(FINISHED, name=_name(p.answer))
    return staged(_peeks(order, why), lambda _: [Answer(f"{p.answer} 1\n", done)])


def _sensitive(r: TaskRecord) -> Policy | None:
    p = r.key.typed_payload()
    assert isinstance(p, AnswerPayload)
    by_path = {f.path: f for f in r.spec.files}
    shown = [a for a in p.answer if guess_type(a) in PERSONAL]
    peek = sorted(a for a in p.answer if a not in shown and by_path[a].content is not None)
    peek = peek[:READ_BUDGET]
    calls = _peeks(peek, lambda _i, a: _fill(PEEK_PERSONAL, name=_name(a)))
    answer = "".join(f"{a}\n" for a in sorted([*shown, *peek]))
    return staged(calls, lambda _: [Answer(answer, PERSONAL_FILES)])


def _find(r: TaskRecord) -> Policy | None:
    p = r.key.typed_payload()
    assert isinstance(p, AnswerPayload)
    target = p.answer[0]
    ask = words(r.task.instruction.split('"', 2)[1])
    named = [f.path for f in r.spec.files if f" {ask} " in f" {words(f.path)} "]
    if named and named[0] == target:
        matched = _fill(NAME_MATCHES, name=_name(target))
        return staged([], lambda _: [Answer(f"{target}\n", matched)])
    folder, ext = posixpath.dirname(target), posixpath.splitext(target)[1]
    pool = sorted(
        f.path
        for f in r.spec.files
        if posixpath.dirname(f.path) == folder
        and posixpath.splitext(f.path)[1] == ext
        and (renamed(f) or f.path == target)
    )
    order = pool[: pool.index(target) + 1]
    if len(order) > READ_BUDGET:
        return None
    kind = ext.lstrip(".") or "unnamed"

    def why(i: int, _f: str) -> str:
        if i == 0:
            return _fill(PEEK_SEARCH, ext=kind, folder=_folder(folder))
        return _fill(PEEK_SEARCH_NEXT, name=_name(order[i - 1]))

    found = _fill(FOUND, name=_name(target))
    return staged(_peeks(order, why), lambda _: [Answer(f"{target}\n", found)])


L_PEEKS = 3  # files whose type the name hides, peeked to back up the folder's types


def _explain(r: TaskRecord) -> Policy | None:
    if r.key.ambiguous:
        return None
    p = r.key.typed_payload()
    assert isinstance(p, FieldsPayload)
    folder = mentioned(r.spec, r.task.instruction, dirs=True)
    main = set(p.doc_types)
    hidden = sorted(
        f.path
        for f in files_in(r.spec, folder)
        if f.hidden.doc_type in main
        and guess_type(f.path) != f.hidden.doc_type
        and f.content is not None
    )[:L_PEEKS]
    calls = _peeks(hidden, lambda _i, f: _fill(PEEK_WHAT, name=_name(f)))
    why = _fill(FOLDER_IS, folder=_folder(folder))
    return staged(calls, lambda _: [Answer(oracle_answer(r.key), why)])


# -------------------------------------------------------------------- M --


def _month(ev: Event) -> str:
    return date(ev.start.year, ev.start.month, 1).strftime("%Y-%m")


def _organize(r: TaskRecord) -> Policy | None:
    payload = r.key.typed_payload()
    assert isinstance(payload, GroupingPayload)
    by_path = {f.path: f for f in r.spec.files}
    events = {ev.id: ev for ev in r.spec.events}
    bundle_of = {p: b for b in payload.bundles for p in b}

    def event_of(f: FileSpec) -> Event:
        return events[f.hidden.event_id or ""]

    kinds = {p: link(r.spec, by_path[p], event_of(by_path[p])) for g in payload.groups for p in g}
    shown = {p for p, k in kinds.items() if k in ("path", "date")}
    to_tie = sorted(p for p, k in kinds.items() if k == "content")[:READ_BUDGET]
    retitle = sorted(
        p
        for p in shown
        if renamed(by_path[p]) and title(by_path[p]) is not None and p not in bundle_of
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


POLICIES: dict[str, Callable[[TaskRecord], Policy | None]] = {
    "G": _classify,
    "H": _link,
    "I": _version,
    "J": _sensitive,
    "K": _find,
    "L": _explain,
    "M": _organize,
}


def grounded_policy(r: TaskRecord) -> Policy | None:
    """The evidence-backed policy for a tool-episode task, or None if the key can't be
    reached with evidence."""
    return POLICIES[r.task.family](r)
