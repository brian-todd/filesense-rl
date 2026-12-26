"""Evidence-backed oracle policies (families G-M): they score well, stay in budget, claim
nothing they haven't shown, and never leak."""

from pathlib import Path

import pytest

from filesense_rl.content.resolve import Content
from filesense_rl.env.agent import Answer, Recorder, ToolCall, run_agents
from filesense_rl.render.chat import episode_example
from filesense_rl.render.leak import leaks
from filesense_rl.render.prompt import episode_messages
from filesense_rl.schema import AnswerPayload, EnvConfig, GroupingPayload, StepResult
from filesense_rl.solvers.grounded import (
    FIX_BARE_NAME,
    FIX_TWO_PATHS,
    VOCAB,
    _a,
    _probs,
    grounded_policy,
    staged,
    with_slip,
)
from filesense_rl.tasks.build import EPISODES, TaskRecord, build_task
from filesense_rl.tasks.evidence import READ_BUDGET, link

PER_FAMILY = 6
MIN_TASK_SCORE = 0.7


def test_probabilities_sum_to_one() -> None:
    for n in (2, 3, 4, 7):
        opts = [f"o{i}" for i in range(n)]
        lines = _probs(opts, "o1", 0.9).splitlines()
        ps = {line.split()[0]: float(line.split()[1]) for line in lines}
        assert abs(sum(ps.values()) - 1) < 1e-9
        assert max(ps, key=ps.__getitem__) == "o1"


def test_article() -> None:
    assert _a("invoice") == "an invoice"
    assert _a("tax_form") == "a tax_form"


def test_staged_plans_after_its_first_calls() -> None:
    seen: list[int] = []

    def rest(steps: list[StepResult]):
        seen.append(len(steps))
        return [ToolCall("ls", []), Answer("done")]

    policy = staged([ToolCall("peek", ["a"])], rest)
    step = StepResult(index=0, tool="peek", argv=["a"], stdout="", stderr="", exit_code=0)
    assert policy([]) == ToolCall("peek", ["a"])
    assert policy([step]) == ToolCall("ls", [])
    assert policy([step, step]) == Answer("done")
    assert seen == [1]  # planned once, from the first calls' results


@pytest.fixture(scope="module")
def episodes(sandbox_image: str, tmp_path_factory: pytest.TempPathFactory):
    resolver = Content(Path(tmp_path_factory.mktemp("content")))  # synthetic text only
    records: list[TaskRecord] = []
    for fam in EPISODES:
        i = 0
        while sum(r.task.family == fam for r in records) < PER_FAMILY:
            r = build_task(5150, i, fam, "life-small")
            i += 1
            if grounded_policy(r, resolver) is not None:
                records.append(r)
    recorders = [Recorder(p) for r in records if (p := grounded_policy(r, resolver)) is not None]
    items = [(r.spec, r.task, r.key, rec) for r, rec in zip(records, recorders, strict=True)]
    eps = run_agents(items, resolver=resolver, image=sandbox_image)
    return list(zip(records, recorders, eps, strict=True))


def test_scores_budget_and_no_leaks(episodes) -> None:
    limit = EnvConfig().max_steps
    for r, rec, e in episodes:
        final = rec.actions[-1]
        assert isinstance(final, Answer)
        assert e.score.hard_fail is None, r.task.id
        assert e.peeks <= READ_BUDGET
        assert len(e.steps) < limit
        assert all(s.ok for s in e.steps), (r.task.id, [s for s in e.steps if not s.ok])
        if not final.guess:  # a best guess may be wrong
            assert e.score.task_score >= MIN_TASK_SCORE, (r.task.id, e.score)
        assert all(a.why for a in rec.actions if a is not rec.actions[-1] or r.task.family != "M")
        ex = episode_example(
            task_id=r.task.id,
            family=r.task.family,
            prompt=episode_messages(r.task, r.spec),
            actions=rec.actions,
            steps=e.steps,
            score=e.score.reward,
        )
        assert leaks(ex, r.spec, VOCAB) == [], r.task.id


def test_organize_moves_only_tied_files(episodes) -> None:
    for r, _rec, e in episodes:
        if r.task.family != "M":
            continue
        payload = r.key.typed_payload()
        assert isinstance(payload, GroupingPayload)
        by_path = {f.path: f for f in r.spec.files}
        events = {ev.id: ev for ev in r.spec.events}
        peeked = {s.argv[0] for s in e.steps if s.peeked}
        moved = {a for s in e.steps if s.tool == "mv" for a in s.argv if a in by_path}
        bundled = {p for b in payload.bundles for p in b}
        for p in moved - bundled:
            k = link(r.spec, by_path[p], events[by_path[p].hidden.event_id or ""])
            assert k in ("path", "date") or (k == "content" and p in peeked), (r.task.id, p, k)


def test_answers_claim_only_shown_files(episodes) -> None:
    """H and J name a file only if its name says so or the episode peeked it."""
    for r, rec, e in episodes:
        if r.task.family not in ("H", "J"):
            continue
        final = rec.actions[-1]
        assert isinstance(final, Answer)
        peeked = {s.argv[0] for s in e.steps if s.peeked}
        by_path = {f.path: f for f in r.spec.files}
        events = {ev.id: ev for ev in r.spec.events}
        for p in final.text.splitlines():
            if r.task.family == "H":
                k = link(r.spec, by_path[p], events[by_path[p].hidden.event_id or ""])
                assert k in ("path", "date") or p in peeked, (r.task.id, p)
            else:
                from filesense_rl.solvers.heuristic import PERSONAL, guess_type

                assert guess_type(p) in PERSONAL or p in peeked, (r.task.id, p)


def _tasks(family: str, n: int = 150):
    return [build_task(6262, i, family, "life-small") for i in range(n)]


def test_find_searches_then_answers_from_a_name_only_when_one_name_matches(
    tmp_path: Path,
) -> None:
    from filesense_rl.solvers.grounded import NAME_MATCHES, PEEK_MATCHES
    from filesense_rl.tasks.evidence import words

    resolver = Content(tmp_path)
    seen = set()
    for r in _tasks("K"):
        policy = grounded_policy(r, resolver)
        if policy is None:
            continue
        target = r.key.typed_payload().answer[0]
        search = policy([])
        # The search's word comes from the request and is in the file's path.
        assert isinstance(search, ToolCall)
        assert search.tool == "find"
        assert search.args[:2] == [".", "-ipath"]
        word = search.args[2].strip("*")
        assert word in r.task.instruction.lower()
        if word not in target.lower():  # no word of the request is in its path
            seen.add("by content")
            continue  # test_find_by_content_peeks_nameless_files
        found = StepResult(index=0, tool="find", argv=search.args, stdout="", stderr="",
                           exit_code=0, peeked=False)  # fmt: skip
        then = policy([found])
        ask = words(r.task.instruction.split('"', 2)[1])
        named = [f.path for f in r.spec.files if f" {ask} " in f" {words(f.path)} "]
        if isinstance(then, Answer):
            assert (then.why or "").endswith(NAME_MATCHES.removeprefix("{name}"))
            assert len(named) == 1, (r.task.id, named)
            seen.add("name")
        elif then.why == PEEK_MATCHES:
            assert len(named) > 1
            seen.add("several")
        else:
            assert not named, (r.task.id, named)  # "no file name matches" must be true
            assert word in then.args[0].lower()  # it peeks a file the search found
            seen.add("search")
    assert {"name", "search", "by content"} <= seen


def _plays(policy) -> list:
    """A staged policy's actions, played against stand-in results (K's plan doesn't
    depend on what its calls return)."""
    actions: list = []
    steps: list[StepResult] = []
    while not actions or not isinstance(actions[-1], Answer):
        actions.append(policy(steps))
        steps.append(StepResult(index=len(steps), tool="ls", argv=[], stdout="", stderr="",
                                exit_code=0))  # fmt: skip
    return actions


def test_find_by_content_peeks_nameless_files(sandbox_image: str, tmp_path: Path) -> None:
    """K with no word of the request in its file's path: the search, then peeks of the
    files whose names say nothing, in listing order (Downloads, Desktop, Documents first),
    never chosen by the key; then the file whose content is it (1.0), or a best guess at a
    folder (`guess`; half credit or none). No leaks, no hard fails."""
    from filesense_rl.solvers.grounded import _Ctx, _nameless

    resolver = Content(tmp_path)
    picked: dict[bool, list[TaskRecord]] = {False: [], True: []}
    for r in _tasks("K", 300):
        policy = grounded_policy(r, resolver)
        if policy is None:
            continue
        actions = _plays(policy)
        target = r.key.typed_payload().answer[0]
        if actions[0].args[2].strip("*") in target.lower():
            continue  # the search can find it: not this case
        final = actions[-1]
        if len(picked[final.guess]) < 3:
            picked[final.guess].append(r)
        if all(len(v) == 3 for v in picked.values()):
            break
    assert all(len(v) == 3 for v in picked.values()), {k: len(v) for k, v in picked.items()}
    records = [*picked[False], *picked[True]]
    policies = [grounded_policy(r, resolver) for r in records]
    recorders = [Recorder(p) for p in policies if p is not None]
    items = [(r.spec, r.task, r.key, rec) for r, rec in zip(records, recorders, strict=True)]
    eps = run_agents(items, resolver=resolver, image=sandbox_image)
    for r, rec, e in zip(records, recorders, eps, strict=True):
        final = rec.actions[-1]
        assert isinstance(final, Answer)
        payload = r.key.typed_payload()
        assert isinstance(payload, AnswerPayload)
        target = payload.answer[0]
        assert e.score.hard_fail is None, r.task.id
        assert all(s.ok for s in e.steps), r.task.id
        assert e.steps[0].tool == "find"
        peeked = [s.argv[0] for s in e.steps[1:]]
        assert all(s.peeked for s in e.steps[1:])
        nameless = _nameless(_Ctx(r, resolver, False))
        assert peeked == nameless[: len(peeked)]  # the listing's order, not the key's
        if final.guess:
            assert target not in peeked
            assert len(peeked) == min(READ_BUDGET, len(nameless))
            assert e.score.task_score in (0.0, 0.5), (r.task.id, e.score)
        else:
            assert peeked[-1] == target
            assert final.text == f"{target}\n"
            assert e.score.task_score == 1.0
        ex = episode_example(task_id=r.task.id, family="K", prompt=episode_messages(r.task, r.spec),
                             actions=rec.actions, steps=e.steps, score=e.score.reward)  # fmt: skip
        assert leaks(ex, r.spec, VOCAB) == [], r.task.id


def test_explain_states_an_event_type_only_when_shown(tmp_path: Path) -> None:
    from filesense_rl.schema import FieldsPayload
    from filesense_rl.solvers.heuristic import files_in, mentioned

    resolver = Content(tmp_path)
    for r in _tasks("L"):
        policy = grounded_policy(r, resolver)
        p = r.key.typed_payload()
        assert isinstance(p, FieldsPayload)
        if policy is None or p.event_type is None:
            continue
        peeks: list[str] = []
        action = policy([])
        while isinstance(action, ToolCall):
            peeks.append(action.args[0])
            step = StepResult(index=0, tool="peek", argv=action.args, stdout="", stderr="",
                              exit_code=0, peeked=True)  # fmt: skip
            action = policy([step] * len(peeks))
        events = {ev.id: ev for ev in r.spec.events}
        folder = mentioned(r.spec, r.task.instruction, dirs=True)
        ties = [
            link(r.spec, f, events[f.hidden.event_id])
            for f in files_in(r.spec, folder)
            if f.hidden.event_id in events and events[f.hidden.event_id].type == p.event_type
        ]
        by_name_or_date = any(k in ("path", "date") for k in ties)
        assert by_name_or_date or ("content" in ties and peeks), r.task.id


def test_image_mode_ties_nothing_by_photo_text(tmp_path: Path) -> None:
    """With thumbnails, a photo's date and caption don't show, so H never peeks a photo to
    tie it: every file it peeks shows some text."""
    from filesense_rl.content.resolve import peek_shows

    from .photos import fake_fetch

    resolver = Content(fake_fetch(tmp_path / "photos"))
    peeked = 0
    for r in _tasks("H"):
        policy = grounded_policy(r, resolver, image=True)
        if policy is None:
            continue
        by_path = {f.path: f for f in r.spec.files}
        steps: list[StepResult] = []
        action = policy(steps)
        while isinstance(action, ToolCall):
            assert action.args[0] == "--image"  # asks for a thumbnail
            assert peek_shows(resolver, r.spec, by_path[action.args[1]], True), r.task.id
            peeked += 1
            steps.append(StepResult(index=len(steps), tool="peek", argv=action.args,
                                    stdout="", stderr="", exit_code=0, peeked=True))  # fmt: skip
            action = policy(steps)
    assert peeked > 0


def _slip_episode(kind: str, image: bool) -> tuple[list[ToolCall], list[list[str]]]:
    """A fake policy (ls a folder, peek a file in it, answer) wrapped in a slip: the
    actions it takes, and the tools each of the policy's calls saw beforehand."""
    r = build_task(808, 6, "G", "life-small")
    folders: dict[str, list[str]] = {}
    for f in r.spec.files:
        if "/" in f.path:
            folders.setdefault(f.path.rsplit("/", 1)[0], []).append(f.path)
    folder, paths = next((d, ps) for d, ps in sorted(folders.items()) if len(ps) > 1)
    target = paths[0]
    listing = "".join(p.rsplit("/", 1)[1] + "\n" for p in paths)
    seen: list[list[str]] = []
    flag = ["--image"] if image else []

    def policy(steps: list[StepResult]):
        seen.append([s.tool for s in steps])
        if not steps:
            return ToolCall("ls", [folder], "Look.")
        if len(steps) == 1:
            return ToolCall("peek", [*flag, target], "Peek it.")
        return Answer("x\n", "Done.")

    act = with_slip(policy, r, kind)
    actions, steps = [], []
    while not isinstance(a := act(steps), Answer):
        actions.append(a)
        out = listing if a.tool == "ls" else ""
        steps.append(StepResult(index=len(steps), tool=a.tool, argv=a.args, stdout=out,
                                stderr="", exit_code=0))  # fmt: skip
    return actions, seen


@pytest.mark.parametrize("image", [False, True])
@pytest.mark.parametrize("kind", ["two paths", "bare name"])
def test_with_slip_makes_the_first_peek_wrongly_then_right(kind: str, image: bool) -> None:
    actions, seen = _slip_episode(kind, image)
    ls, bad, fix = actions
    assert ls.tool == "ls"
    assert not ls.mistake
    assert bad.mistake
    assert not fix.mistake
    assert fix.args == ([*(["--image"] if image else []), fix.args[-1]])
    assert bad.args[: len(fix.args) - 1] == fix.args[:-1]  # the flag stays
    if kind == "two paths":
        assert bad.args[:-1] == fix.args
        assert bad.args[-1] != fix.args[-1]
        assert fix.why == f"{FIX_TWO_PATHS} Peek it."
    else:
        assert fix.args[-1].endswith("/" + bad.args[-1])
        assert fix.why == f"{FIX_BARE_NAME} Peek it."
    assert bad.why == "Peek it."
    # The policy never saw the slip's step.
    assert seen == [[], ["ls"], ["ls", "peek"]]
