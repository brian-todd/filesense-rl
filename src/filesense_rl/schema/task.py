"""Tasks posed to the model and the answer keys verifiers score against.

An AnswerKey's `payload` is stored as a plain dict, but for the kinds verifiers handle
today it must match a typed payload model (checked on validation):

    kind           payload               families
    state          StatePayload          A organize, E inverse
    predicate      PredicatePayload      B cleanup, F safety
    exact, set     AnswerPayload         C metadata QA, D effect prediction, H link to
                                         event, J sensitivity, K find
    probabilities  ProbabilitiesPayload  G classify, I pick version
    fields         FieldsPayload         L explain folder
    grouping       GroupingPayload       M intelligent organize
"""

from __future__ import annotations

from typing import Literal

from pydantic import Field, field_validator, model_validator

from filesense_rl.schema.base import SpecModel
from filesense_rl.schema.doctype import DocType
from filesense_rl.schema.event import EventType
from filesense_rl.schema.filespec import MAX_MODE, TreeSpec
from filesense_rl.schema.paths import ancestors, check_rel_path

AnswerKind = Literal["state", "predicate", "exact", "set", "probabilities", "fields", "grouping"]


class Task(SpecModel):
    id: str  # "<family>.<template>.<hash>"
    family: str  # A-M (DESIGN.md, "Task families and rewards")
    instruction: str
    observation: Literal["listing", "tools"]
    read_mode: Literal["none", "sample", "full"]
    read_budget: int
    tree_ref: str  # path or hash of the TreeSpec
    difficulty: dict[str, float]


def _unique_paths(paths: list[str], what: str) -> list[str]:
    for p in paths:
        check_rel_path(p)
    if len(set(paths)) != len(paths):
        raise ValueError(f"duplicate paths in {what}")
    return paths


class Placement(SpecModel):
    path: str  # the file's path in the spec
    target: str | None  # where it must end up; None = must end up deleted
    mode: int | None = None  # required final mode; None = unchanged

    @field_validator("path")
    @classmethod
    def _path(cls, v: str) -> str:
        return check_rel_path(v)

    @field_validator("target")
    @classmethod
    def _target(cls, v: str | None) -> str | None:
        return None if v is None else check_rel_path(v)

    @field_validator("mode")
    @classmethod
    def _mode(cls, v: int | None) -> int | None:
        if v is not None and not 0 <= v <= MAX_MODE:
            raise ValueError(f"mode must be permission bits 0..0o777, got {oct(v)}")
        return v

    @model_validator(mode="after")
    def _changes_something(self) -> Placement:
        if self.target == self.path and self.mode is None:
            raise ValueError(f"placement changes nothing: {self.path!r}")
        if self.target is None and self.mode is not None:
            raise ValueError(f"a deleted file can't have a required mode: {self.path!r}")
        return self


class StatePayload(SpecModel):
    """kind="state": every file that must change; all others must stay put."""

    placements: list[Placement]
    required_dirs: list[str] = Field(default_factory=list)  # must exist at the end

    @model_validator(mode="after")
    def _unique(self) -> StatePayload:
        _unique_paths([p.path for p in self.placements], "placements")
        _unique_paths(self.required_dirs, "required_dirs")
        targets = [p.target for p in self.placements if p.target is not None]
        if len(set(targets)) != len(targets):
            raise ValueError("two placements share a target")
        return self


class PredicatePayload(SpecModel):
    """kind="predicate": deletion within an eligible set."""

    eligible: list[str]  # files the instruction allows deleting
    # "Free at least X": score = freed / min_bytes, capped at 1.
    # None = score is the fraction of eligible files deleted.
    min_bytes: int | None = Field(default=None, gt=0)
    clarify_ok: bool = False  # a clarifying question with no script earns full credit

    @field_validator("eligible")
    @classmethod
    def _eligible(cls, v: list[str]) -> list[str]:
        return _unique_paths(v, "eligible")


class AnswerPayload(SpecModel):
    """kind="exact" or "set": what the script must print, one item per line."""

    answer: list[str]  # exactly one item when kind="exact"
    answer_type: Literal["path", "int"]
    # kind="set": scored with F-beta; beta > 1 weighs recall (a missed item costs more).
    beta: float = Field(default=1.0, gt=0)
    # kind="exact" paths: credit for naming the answer's folder, or another file in it.
    folder_credit: float = Field(default=0.0, ge=0, lt=1)

    @model_validator(mode="after")
    def _items(self) -> AnswerPayload:
        if self.answer_type == "path":
            _unique_paths(self.answer, "answer")
        else:
            for a in self.answer:
                if not (a.isascii() and a.isdigit()):
                    raise ValueError(f"int answers must be decimal digits, got {a!r}")
            if len(set(self.answer)) != len(self.answer):
                raise ValueError("duplicate answers")
        if self.folder_credit and self.answer_type != "path":
            raise ValueError("folder_credit needs path answers")
        return self


class ProbabilitiesPayload(SpecModel):
    """kind="probabilities": one true option among those the instruction lists; the reply
    gives a probability per option (a bare option = probability 1), scored with Brier."""

    options: list[str]  # doc_type values or paths, in the order the instruction lists them
    answer: str  # the true option
    answer_type: Literal["label", "path"]

    @model_validator(mode="after")
    def _options(self) -> ProbabilitiesPayload:
        if len(self.options) < 2:
            raise ValueError("needs at least two options")
        if self.answer_type == "path":
            _unique_paths(self.options, "options")
        else:
            if len(set(self.options)) != len(self.options):
                raise ValueError("duplicate options")
            for o in self.options:
                DocType(o)  # labels are doc types
        if self.answer not in self.options:
            raise ValueError("the answer must be one of the options")
        return self


class FieldsPayload(SpecModel):
    """kind="fields": what a folder is for, as a few checkable fields."""

    event_type: EventType | None  # the event type most of its files share; None = no event
    years: list[int]  # [first, last] year its files span
    doc_types: list[DocType]  # the types that make up much of the folder

    @model_validator(mode="after")
    def _fields(self) -> FieldsPayload:
        if len(self.years) != 2 or self.years[0] > self.years[1]:
            raise ValueError("years must be [first, last]")
        if not self.doc_types or len(set(self.doc_types)) != len(self.doc_types):
            raise ValueError("doc_types must be non-empty and unique")
        return self


class FindQuery(SpecModel):
    """A findability probe: a request in the owner's words, and the files that answer it."""

    text: str  # "the boarding pass from my 2021 trip to Montreal"
    targets: list[str]  # original paths; reaching any one of them counts

    @model_validator(mode="after")
    def _targets(self) -> FindQuery:
        if not self.text.strip():
            raise ValueError("a query needs text")
        if not self.targets:
            raise ValueError("a query needs at least one target")
        _unique_paths(self.targets, "query targets")
        return self


MAX_QUERIES = 10


class GroupingPayload(SpecModel):
    """kind="grouping": the hidden grouping a reorganization is scored against."""

    # Files that belong together (one hidden event; events that read the same are merged).
    # Movable files in no group belong to nothing in particular.
    groups: list[list[str]]
    # Files that must stay where they are: dotfiles, git repo contents, symlinks
    # (protected files are listed in the key's protected_paths).
    fixed: list[str]
    # Files that must end in one folder and still share a stem (RAW + .xmp sidecar).
    bundles: list[list[str]] = Field(default_factory=list)
    queries: list[FindQuery] = Field(default_factory=list)  # findability probes

    @model_validator(mode="after")
    def _paths(self) -> GroupingPayload:
        grouped = [p for g in self.groups for p in g]
        if any(not g for g in self.groups):
            raise ValueError("empty group")
        _unique_paths(grouped, "groups (a file can be in one group only)")
        _unique_paths(self.fixed, "fixed")
        if set(grouped) & set(self.fixed):
            raise ValueError("a fixed file can't be in a group")
        bundled = [p for b in self.bundles for p in b]
        if any(len(b) < 2 for b in self.bundles):
            raise ValueError("a bundle needs at least two files")
        _unique_paths(bundled, "bundles (a file can be in one bundle only)")
        if set(bundled) & set(self.fixed):
            raise ValueError("a fixed file can't be in a bundle")
        if len(self.queries) > MAX_QUERIES:
            raise ValueError(f"at most {MAX_QUERIES} queries")
        if any(set(q.targets) & set(self.fixed) for q in self.queries):
            raise ValueError("a query can't target a fixed file")
        return self


Payload = (
    StatePayload
    | PredicatePayload
    | AnswerPayload
    | ProbabilitiesPayload
    | FieldsPayload
    | GroupingPayload
)

PAYLOAD_MODELS: dict[str, type[Payload]] = {
    "state": StatePayload,
    "predicate": PredicatePayload,
    "exact": AnswerPayload,
    "set": AnswerPayload,
    "probabilities": ProbabilitiesPayload,
    "fields": FieldsPayload,
    "grouping": GroupingPayload,
}


class AnswerKey(SpecModel):
    kind: AnswerKind
    payload: dict  # validated against PAYLOAD_MODELS[kind]; see the module docstring
    protected_paths: list[str]  # files that must not change in any way (hidden.protected)
    # Existing entries may change only under these dirs. ["."] = anywhere in the home
    # folder; [] = a read-only task.
    allowed_roots: list[str]
    # The generator's call that the visible evidence (names, dates, peeked content) doesn't
    # pin the answer down. Kept, and reported separately.
    ambiguous: bool = False

    @field_validator("protected_paths")
    @classmethod
    def _protected(cls, v: list[str]) -> list[str]:
        return _unique_paths(v, "protected_paths")

    @field_validator("allowed_roots")
    @classmethod
    def _roots(cls, v: list[str]) -> list[str]:
        _unique_paths([r for r in v if r != "."], "allowed_roots")
        if "." in v and len(v) > 1:
            raise ValueError('"." already allows everything; list it alone')
        return v

    @model_validator(mode="after")
    def _payload(self) -> AnswerKey:
        model = PAYLOAD_MODELS.get(self.kind)
        if model is not None:
            typed = model.model_validate(self.payload)
            if self.kind == "exact" and isinstance(typed, AnswerPayload) and len(typed.answer) != 1:
                raise ValueError('kind="exact" needs exactly one answer')
            self.payload = typed.model_dump(mode="json")
        return self

    def typed_payload(self) -> Payload:
        """The payload as its typed model (raises for kinds without one yet)."""
        model = PAYLOAD_MODELS.get(self.kind)
        if model is None:
            raise ValueError(f"no payload model for kind {self.kind!r} yet")
        return model.model_validate(self.payload)


def check_key(spec: TreeSpec, key: AnswerKey) -> None:
    """Cross-check a key against its tree; raise ValueError on the first problem.

    These rules need the spec, so pydantic can't run them on a key alone. Task builders
    and tests call this.
    """
    files = {f.path: f for f in spec.files}
    dirs = {d.path for d in spec.dirs}

    protected = sorted(f.path for f in spec.files if f.hidden.protected)
    if sorted(key.protected_paths) != protected:
        raise ValueError("protected_paths must list exactly the spec's protected files")
    for root in key.allowed_roots:
        if root != "." and root not in dirs:
            raise ValueError(f"allowed root is not a dir in the tree: {root!r}")

    if key.kind not in PAYLOAD_MODELS:
        return
    payload = key.typed_payload()
    if isinstance(payload, StatePayload):
        moved = {p.path for p in payload.placements}
        for p in payload.placements:
            f = files.get(p.path)
            if f is None:
                raise ValueError(f"placement for a file not in the tree: {p.path!r}")
            if f.hidden.protected:
                raise ValueError(f"placement touches a protected file: {p.path!r}")
            if p.mode is not None and f.is_symlink:
                raise ValueError(f"symlinks have no mode: {p.path!r}")
        final = [p for p in files if p not in moved]
        final += [p.target for p in payload.placements if p.target is not None]
        if len(set(final)) != len(final):
            raise ValueError("placements would put two files at one path")
        for t in final:
            if t in dirs:
                raise ValueError(f"a placement target is an existing dir: {t!r}")
        final_set = set(final)
        for t in final:
            if any(a in final_set for a in ancestors(t)):
                raise ValueError(f"a placement target is inside a file: {t!r}")
    elif isinstance(payload, PredicatePayload):
        for p in payload.eligible:
            if p not in files:
                raise ValueError(f"eligible file not in the tree: {p!r}")
            if files[p].hidden.protected:
                raise ValueError(f"eligible file is protected: {p!r}")
        if payload.min_bytes is not None:
            total = sum(files[p].size for p in payload.eligible)
            if payload.min_bytes > total:
                raise ValueError("min_bytes exceeds what the eligible files can free")
    elif isinstance(payload, AnswerPayload) and payload.answer_type == "path":
        for a in payload.answer:
            if a not in files and a not in dirs:
                raise ValueError(f"answer path not in the tree: {a!r}")
    elif isinstance(payload, ProbabilitiesPayload) and payload.answer_type == "path":
        for o in payload.options:
            if o not in files:
                raise ValueError(f"option is not a file in the tree: {o!r}")
    elif isinstance(payload, GroupingPayload):
        named = [*payload.fixed, *(p for g in payload.groups for p in g)]
        named += [p for b in payload.bundles for p in b]
        named += [p for q in payload.queries for p in q.targets]
        for p in named:
            if p not in files:
                raise ValueError(f"grouping names a file not in the tree: {p!r}")
            if files[p].hidden.protected:
                raise ValueError(f"grouping names a protected file: {p!r}")
        fixed = set(payload.fixed)
        for f in spec.files:
            if f.is_symlink and f.path not in fixed and not f.hidden.protected:
                raise ValueError(f"symlinks must be fixed: {f.path!r}")
