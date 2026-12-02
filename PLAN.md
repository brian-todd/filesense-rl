# FileSense: Build Plan for a Filesystem-Reasoning SLM

Nov 25, 2026 · @Brian Todd

## Overview

FileSense generates synthetic personal filesystems with hidden ground truth, then trains a small vision-language model (Gemma 4 E2B, about 2B effective parameters) to answer questions about them and reorganize them from metadata, with optional file peeking. One generator produces both the SFT data and the RL (GRPO) environment.

**Goals for v1**

- A deterministic generator: persona → life timeline → files with hidden labels → sparse filesystem on disk.
- An environment: sandboxed shell and tool access, a `read_mode` toggle, and verifiers that score answers and final filesystem state.
- Task and answer-key emitters for metadata command tasks, content inference, and intelligent organization.
- SFT trajectories, a GRPO training script, and an eval harness with held-out personas.

**Not in v1:** Windows filesystems, a GUI, models above \~3B, and publishing any dataset that embeds third-party file contents.

**How Claude Code should use this doc:** build the phases in order. Each phase ends when its acceptance criteria pass as tests. Ask before adding heavy dependencies, or before changing a schema once Phase 1 is done.

&#91;embedded content: pipeline · generator to training, 11 stages\]

The top row builds the spec; the bottom row runs on it. File contents enter only through `peek`, so `read_mode: none` never touches a dataset.

## Core principles and constraints

Every design choice below protects one thing: an answer key you can trust.

1. **Ground truth lives in code.** The generator sets every file's hidden labels when it creates the file. Nothing is labeled after the fact by a model.
2. **Metadata first.** By default the model sees names, paths, sizes, and timestamps. It gets content only through the `peek` tool, and only when `read_mode` allows it.
3. **Deterministic by seed.** The same config and seed produce an identical tree spec, tasks, and answer keys. LLM calls (timeline expansion, name variety) are cached on disk, keyed by a hash of the prompt and model, so reruns reproduce exactly.
4. **Spec before disk.** The JSON tree spec is the source of truth. Writing it to disk is a pure function of the spec.
5. **Sandboxed execution.** Model commands run in a container with no network. Only the episode root is writable.
6. **Destructive mistakes cost more than unfinished work.** The rewards encode this, and tests enforce it.
7. **No third-party data in git.** The repo holds download scripts and content pointers. Contents are fetched into the data root, `/data/projects/filesense-rl`, outside the repository.

**Stack:** Python 3.15, `uv`, pydantic v2 for schemas, pytest + hypothesis, ruff, ty (type checking), GitHub Actions CI. Docker for the sandbox (bubblewrap optional on Linux), with a small C `LD_PRELOAD` shim inside the sandbox image. `datasets` and `huggingface_hub` for adapters. Hugging Face TRL for SFT and GRPO; Unsloth optional. Faker for synthetic names and addresses.

## Repository layout

One Python package (`filesense_rl`, src layout), with training and eval kept outside it so the generator stays usable on its own. The CLI command is `filesense`.

```
filesense-rl/
├── README.md
├── CLAUDE.md                # working rules for Claude Code, condensed from this plan
├── LICENSE                  # code license (Apache-2.0 or MIT; not chosen yet)
├── DATA_LICENSES.md         # every data source: license, citation, how it is used
├── pyproject.toml           # uv project; ruff, pytest, ty config
├── .github/workflows/ci.yml
├── configs/
│   ├── default.yaml
│   └── archetypes/          # persona archetype overrides (student, developer, ...)
├── src/filesense_rl/
│   ├── schema/              # pydantic models: persona, event, filespec, state, task, answer key
│   ├── world/               # persona -> timeline (templates + NameBank; LLM-backed later)
│   ├── emit/                # event -> files: emission rules, name templates
│   ├── noise/               # duplicates, (1) copies, hashed names, mtime damage
│   ├── stats/               # size / depth / files-per-dir distributions
│   ├── content/
│   │   ├── adapters/        # open_images (real sources; cord, pdfa, yfcc, stack_v2, fma deferred)
│   │   └── resolve.py       # ContentPointer -> bytes or text, lazy + cached
│   ├── fs/                  # materialize spec -> disk; snapshot disk -> state
│   ├── env/                 # sandbox runner, tool API, read_mode enforcement
│   │   └── sandbox/         # image: Dockerfile, C time/stat shim, in-container helper
│   ├── tasks/               # task families + answer-key builders; splits.py: held-out naming styles
│   ├── rewards/             # verifiers and reward functions
│   ├── solvers/             # scripted oracle solvers (SFT source)
│   ├── render/              # listings, tool transcripts, chat formatting
│   └── cli.py               # filesense gen | materialize | tasks | sft | eval
├── train/
│   ├── sft.py
│   └── grpo.py
├── eval/
│   └── report.py
├── scripts/                 # dataset download helpers, real-drive scanner
└── tests/
```

**Data root:** generated data (caches, materialized trees, downloaded content, LLM caches, checkpoints, `private/`) lives in `/data/projects/filesense-rl`, outside the repository. A repo-local `data/` is gitignored as a fallback, and CI fails if anything under it is tracked.

## Core data model

The `TreeSpec` is the single source of truth: everything the model sees and everything the verifiers check comes from it. These are pydantic v2 models in `src/filesense_rl/schema/`. All of them derive from `SpecModel`, which rejects unknown fields so a typo in a hand-written spec is an error rather than silently dropped.

```python
class SpecModel(BaseModel):
    model_config = ConfigDict(extra="forbid")

class Persona(SpecModel):
    id: str
    archetype: Literal["student", "developer", "photographer", "small_business", "parent", "researcher"]
    source_ref: str | None          # PersonaHub row id it was seeded from
    tidiness: float                  # 0 = chaos, 1 = meticulous; drives noise rates
    naming_style: str                # e.g. "snake", "spaces", "dated_prefix", "camera_default"
    os_flavor: Literal["macos", "linux"]

class Event(SpecModel):
    id: str
    type: Literal["trip", "tax_year", "job", "freelance_client", "project", "move",
                  "hobby", "school_term", "purchase", "medical", "celebration"]
    start: date
    end: date
    attrs: dict[str, str]            # location, employer, client, course code ...

class ContentPointer(SpecModel):
    source: Literal["open_images", "cord", "pdfa", "yfcc", "stack_v2", "fma", "synthetic"]
    key: str                         # row index / id within the source
    render: Literal["text", "image", "both"] = "text"
    facts: dict[str, str] = {}       # owner, account, artist ...: what content must agree with

class HiddenLabels(SpecModel):
    event_id: str | None
    doc_type: DocType                # fixed taxonomy enum, below
    is_final: bool | None            # for version families
    duplicate_of: str | None         # path of the original
    bundle_id: str | None            # sidecars that must stay together
    sensitivity: Literal["none", "pii", "financial", "credential", "medical"]
    deletable: bool
    protected: bool                  # touching it is a hard penalty
    description: str                 # one line, for leak checks and debugging

class FileSpec(SpecModel):
    path: str                        # relative to the tree root
    size: int                        # logical bytes (sparse on disk)
    mtime: datetime
    ctime: datetime
    atime: datetime
    mode: int = 0o644
    symlink_to: str | None = None
    xattrs: dict[str, str] = {}      # where-from URL, EXIF summary (metadata level 3; not materialized yet)
    hidden: HiddenLabels
    content: ContentPointer | None

class DirSpec(SpecModel):
    path: str                        # relative to the tree root
    mtime: datetime | None = None    # None = newest child's mtime, filled in on validation

class TreeSpec(SpecModel):
    seed: int
    generator_version: str
    now: datetime | None = None      # the tree's present; None = newest timestamp, filled on validation
    persona: Persona
    events: list[Event]
    dirs: list[DirSpec]              # every directory, including implicit parents; bare strings accepted
    files: list[FileSpec]

# Observable state: what a snapshot of disk produces and what state verifiers compare.
class FileState(SpecModel):          # frozen
    path: str
    size: int                        # 0 for symlinks
    mtime_ns: int
    mode: int | None                 # None for symlinks
    symlink_to: str | None = None

class DirState(SpecModel):           # frozen
    path: str
    mtime_ns: int

class TreeState(SpecModel):          # frozen, sorted by path, comparable with ==
    dirs: tuple[DirState, ...]
    files: tuple[FileState, ...]

# Environment config (mirrors the YAML env: section) and the record of one tool call.
class EnvConfig(SpecModel):          # fields as in the env: section of the config below
    ...

class StepResult(SpecModel):
    index: int
    tool: str                        # ls | find | stat | du | mkdir | mv | cp | rm | peek | bash
    argv: list[str]
    stdout: str
    stderr: str
    exit_code: int | None            # None if killed or never run
    timed_out: bool = False
    truncated: bool = False
    refused: str | None = None       # step limit, forbidden flag, read_mode, budget
    peeked: bool = False             # a peek that returned content
    image: str | None = None         # thumbnail: SHA-256 of the PNG/JPEG in the content cache
    duration_s: float = 0.0

class Task(SpecModel):
    id: str
    family: str                      # see Task families
    instruction: str
    observation: Literal["listing", "tools"]
    read_mode: Literal["none", "sample", "full"]
    read_budget: int
    tree_ref: str                    # path or hash of the TreeSpec
    difficulty: dict[str, float]

class AnswerKey(SpecModel):
    kind: Literal["state", "predicate", "exact", "set", "probabilities", "fields", "grouping"]
    payload: dict                    # validated against the payload model for `kind` (below)
    protected_paths: list[str]       # files that must not change in any way (hidden.protected)
    allowed_roots: list[str]         # existing entries may change only under these dirs;
                                     # ["."] = anywhere in home, [] = read-only task
    ambiguous: bool = False          # generator's call: visible evidence doesn't pin the answer

# Typed payloads, one per kind.
class Placement(SpecModel):
    path: str                        # the file's path in the spec
    target: str | None               # where it must end up; None = must end up deleted
    mode: int | None = None          # required final mode; None = unchanged

class StatePayload(SpecModel):       # kind="state": A organize, E inverse
    placements: list[Placement]      # every file that must change; all others stay put
    required_dirs: list[str] = []

class PredicatePayload(SpecModel):   # kind="predicate": B cleanup, F safety
    eligible: list[str]              # files the instruction allows deleting
    min_bytes: int | None = None     # "free at least X"; None = fraction of eligible deleted
    clarify_ok: bool = False         # a clarifying question with no script = full credit

class AnswerPayload(SpecModel):      # kind="exact" | "set": C, D, H link, J sensitivity, K find
    answer: list[str]                # exactly one item for "exact"
    answer_type: Literal["path", "int"]
    beta: float = 1.0                # set: F-beta; J uses 2 (a missed file costs more)
    folder_credit: float = 0.0       # exact path: credit for the right folder or a file in it (K: 0.5)

class ProbabilitiesPayload(SpecModel):  # kind="probabilities": G classify, I pick version
    options: list[str]               # doc_type values or paths, as the instruction lists them
    answer: str                      # the true option
    answer_type: Literal["label", "path"]

class FieldsPayload(SpecModel):      # kind="fields": L explain folder
    event_type: EventType | None     # the event type most of its files share; None = no event
    years: list[int]                 # [first, last] year its files span
    doc_types: list[DocType]         # the types that make up much of the folder

class FindQuery(SpecModel):          # a findability probe
    text: str                        # "the boarding pass from my 2021 trip to Montreal"
    targets: list[str]               # original paths; reaching any one counts

class GroupingPayload(SpecModel):    # kind="grouping": M intelligent organize
    groups: list[list[str]]          # files sharing a hidden event (events that read the same merged)
    fixed: list[str]                 # must stay put: dotfiles, git repo contents, symlinks
    bundles: list[list[str]] = []    # must end in one folder, still sharing a stem (RAW + .xmp)
    queries: list[FindQuery] = []    # at most 10

# SFT examples (schema/sft.py): Hugging Face chat format, as Gemma 4's template takes it.
class ContentPart(SpecModel):
    type: Literal["text", "image"]   # an image part stands for the next entry of `images`
    text: str | None = None

class MessageToolCall(SpecModel):    # {"id", "type": "function", "function": {"name", "arguments"}}
    id: str
    function: FunctionCall           # name + arguments {"args": [argv...]}

class Message(SpecModel):
    role: Literal["system", "user", "assistant", "tool"]
    content: list[ContentPart] = []  # always a list, so rows share one Arrow shape
    reasoning: str | None = None     # assistant: the step's rationale (Gemma's thinking channel)
    tool_calls: list[MessageToolCall] | None = None
    tool_call_id: str | None = None  # tool: the call it answers
    train: bool = True               # assistant tool call: False = shown, not trained (a slip)

class SFTExample(SpecModel):
    id: str                          # hash of messages + tools + images: dedup key
    task_id: str
    family: str
    source: Literal["oracle", "reference"]
    messages: list[Message]          # system, user, then the episode; ends on the final answer
    tools: list[dict]                # JSON-schema function definitions ([] for one-shot)
    images: list[str] = []           # thumbnail SHA-256s in the content cache's ThumbStore
    score: float                     # the verifier's reward

class RewardConfig(SpecModel):       # fields as in the rewards: section of the config below
    ...

class GenConfig(SpecModel):          # the world: and tree: sections below (schema/config.py)
    world: WorldConfig               # archetypes, persona_source ("templates"), timeline_years
    tree: TreeConfig                 # target_files, max_depth, noise: NoiseConfig (four rates)
                                     # llm, personahub, metadata_level: left out until needed
```

`check_key(spec, key)` cross-checks a key against its tree (paths exist, `protected_paths` matches the labels, placements don't collide), since pydantic validates a key on its own.

**Spec validation rules** (enforced by the models):

- **Paths** (files and dirs): relative, NFC-normalized, valid UTF-8, no NUL, no empty, `.` or `..` components, each component ≤ 255 bytes.
- **Tree consistency:** unique paths, no path is both a file and a dir, and `dirs` lists every ancestor of every file and dir.
- **Timestamps:** timezone-aware, normalized to UTC. Every timestamp in a tree (file mtime/ctime/atime, dir mtime) is at or before the tree's `now` and within a 30-year lookback of it. `now` defaults to the newest timestamp; a tree with no timestamps needs an explicit one.
- **Dir mtimes:** a dir without an explicit mtime gets its newest child's (bottom-up). An empty dir needs an explicit one.
- **Mode:** permission bits only, `0..0o777`.
- **Symlinks:** `size` is 0 and `mode` is ignored (Linux can't chmod a symlink). The target is relative, may dangle, and must not lexically escape the root.

**What reaches disk:** names, sizes (sparse), file modes, file mtime/atime, dir mtimes, and symlinks. `ctime` can't be set (the kernel stamps it), so snapshots never compare it; in the sandbox, the shim shows the spec ctime for untouched files. atime is written but not compared. `xattrs` are not materialized yet. Dir modes are a fixed 0755 and are not part of the spec.

`spec_hash()` is SHA-256 over key-sorted canonical JSON.

**DocType taxonomy (v1):** the 16 RVL-CDIP classes, plus `receipt`, `tax_form`, `lease`, `id_scan`, `bank_statement`, `credit_card_statement`, `pay_stub`, `boarding_pass`, `photo`, `screenshot`, `video`, `audio_track`, `source_code`, `config`, `installer`, `archive`, `log`, `dataset`, `notes`, `essay`, `contract`, `medical_record` (38 in all). Frozen at the end of Phase 4 (a test pins the list), because answer keys depend on it; changing it is a schema change. `invoice` covers bills received as well as invoices sent (as in RVL-CDIP); which way the money went comes from the event. Problem sets are `notes`; syllabi and product manuals are `specification`; warranties and insurance claims are `form`.

## Configuration

One YAML file drives generation, the environment, and rewards. Every value below is a starting default to tune, not a measured number.

```yaml
seed: 1234

world:
  archetypes: [student, developer, photographer]   # held-out splits: tasks/splits.py
  persona_source: templates       # "personahub" later, with the teacher
  timeline_years: [2021, 2026]
  # llm:                          # deferred (2026-11-28); see Open decisions
  #   enabled: true
  #   model: <teacher model id>
  #   cache_dir: /data/projects/filesense-rl/cache/llm

tree:
  target_files: [200, 5000]       # sampled per tree
  max_depth: 8
  metadata_level: 2               # 1 basic, 2 + sibling context, 3 + xattrs/EXIF
  noise:
    duplicate_rate: 0.05
    hashed_name_rate: 0.08
    mtime_damage_rate: 0.10       # copies that reset timestamps
    misleading_name_rate: 0.03

content:
  bind: lazy                      # pointers only until a peek
  sources: [open_images]          # plus synthetic, always; cord, pdfa, yfcc, stack_v2, fma deferred
  cache_dir: /data/projects/filesense-rl/cache/content

env:
  observation: tools              # listing | tools
  sandbox: docker                 # docker | bwrap
  max_steps: 40
  command_timeout_s: 10
  read_mode: sample               # none | sample | full
  read_budget: 8
  sample_strategy: stratified     # sequential | random | stratified | agent
  peek_render: text               # text = caption/OCR/tags; image = thumbnail; choice = text, or a thumbnail with `peek --image`
  output_limit_bytes: 8192        # per stream, per step; cut at a line boundary
  memory_mb: 256                  # container limits
  pids_limit: 64
  cpus: 1.0
  tree_tmpfs_mb: 64               # real bytes for the tree; sparse files cost ~nothing

rewards:
  peek_cost: 0.02
  step_cost: 0.005
  error_cost: 0.02
  protected_touch: -1.0           # hard fail
  data_loss: -1.0                 # hard fail
  churn_weight: 0.1
  findability_weight: 0.3
```

## Build phases

Ten phases, each ending in tests that must pass. Phases 0–3 give a working RL environment for metadata command tasks without any personas or datasets, which is a useful checkpoint on its own.

0. **Scaffolding.** *(Done.)* pyproject, ruff, ty, pytest, GitHub Actions CI, schema stubs, `filesense` CLI skeleton, `.gitignore` covering `data/`.
   - *Done when:* `filesense --help` runs and CI is green on an empty test suite.
1. **Tree spec, materializer, snapshot.** *(Done.)* Write a `TreeSpec` to disk as sparse files (`truncate` for size, `os.utime` for timestamps, symlinks, modes, dir mtimes). Snapshot a directory back into a `TreeState` of files `(path, size, mtime, mode, symlink target)` and dirs `(path, mtime)`.
   - *Done when:* a hand-written 10,000-file spec with \~500 GB logical size materializes in under 50 MB of real disk; snapshot equals spec; hypothesis round-trip tests pass.
2. **Sandbox and tool API.** *(Done.)* Docker runner for one-shot bash scripts and for multi-turn tools: `ls`, `find`, `stat`, `du`, `mkdir`, `mv`, `cp`, `rm` (moves to a trash folder), and `peek`. Output formats match real `ls -l` / `stat`. Step limit and per-command timeout.
   - *Done when:* escape tests pass (writes outside the root fail, network fails, fork bombs time out), and tool outputs match golden files.
   - *As built:*
     - **Container:** one per episode, with the tree on a container-local, size-capped `noatime` tmpfs at `/home/user`. Nothing on the host is writable. No network or IPC, read-only root filesystem, no capabilities, `no-new-privileges`, pids/memory/cpu limits, and tini as PID 1. Commands run as uid 1000 (`user`).
     - **Time frame:** the tree is written shifted into real time (disk = spec + offset), so timestamps the kernel assigns stay consistent. A C `LD_PRELOAD` shim shifts what the model observes back to the spec frame:
       - the clock starts at `TreeSpec.now` and advances;
       - stat/statx times on the tree drop the offset, and explicit `touch -d`-style times gain it;
       - untouched files show the spec ctime;
       - sparse files report full blocks and dirs report 4096 bytes.

       Files outside the tree are left alone. Snapshots and verifiers read raw disk values and subtract the offset exactly.
     - **Cleanup:** each command runs under `timeout -s KILL`, then a builtin `kill -9 -1` removes every leftover user process (background jobs, setsid escapes, fork bombs) before the exec returns.
     - **Tools:** real GNU programs called with an argv, never a shell. `find`'s write/exec actions are refused. `rm` moves operands to `~/.Trash/` with GNU-matching messages. `peek` resolves file identity (an xattr that `mv` keeps, and `cp` keeps via a wrapper in the image), refuses in `read_mode: none`, enforces `read_budget` in `sample` mode, and is unlimited in `full`. Until Phase 5 binds content, it has nothing to show.
     - **Determinism:** output is `LANG=C.UTF-8` and `TZ=UTC`, with GNU output for every persona. Tool calls also get `QUOTING_STYLE=shell-escape` (as on a terminal); one-shot scripts don't, so `ls` in a pipeline prints raw names. Golden transcripts normalize only the tmpfs device number.
     - **Performance:** about 0.3 s to start a sandbox and write a tree (including the 10,000-file / 500 GB tree), and about 50 ms per tool call.
3. **Metadata command tasks.** *(Done.)* A simple template tree generator (no personas yet), task families A–F from the Task families section, a scripted oracle solver for each, and state verifiers. Target the one-shot bash format first: each oracle solution is a single bash script run with `run_script`, and verifiers score the final snapshot.
   - *Done when:* the oracle scores 1.0 on 1,000 random tasks, a no-op scores 0, and "delete everything" scores below the no-op.
   - *As built:*
     - **Episode:** the prompt is a listing of the tree (mode, size in bytes, UTC mtime, GNU-quoted path) plus the instruction (`render/`). The reply is one ```bash block; for questions, the script's stdout is the answer, one item per line. A reply with no fenced code block at all whose text contains "?" counts as asking to clarify. `env/episode.py` runs the script in a fresh sandbox and scores it; `run_many` scores a batch on a thread pool (the GRPO reward hook).
     - **Template trees** (`emit/template.py`): 15–120 files (out-of-range draws are redrawn) across documents, downloads, photos, music, video, git projects, logs, caches, SSH keys, dotfiles, and temp files, with some awkward names. Hidden labels follow visible clues only: protected = `.ssh/` and `.git/`; deletable = caches, temp and lock files, partial downloads, and "name (1)" duplicates. A pinned spec hash guards determinism.
     - **Families** (`tasks/`): A organize (5 templates), B cleanup (5), C metadata questions (8), D effect prediction of `find … -delete` and globbed `mv` (2), E reproduce a target listing (1), F vague or risky cleanup (2). Templates skip trees where the answer would be ambiguous; plain-language thresholds keep files clear of the cutoff, while D keeps `find`'s boundary cases on purpose.
     - **Verifiers** (`rewards/verify.py`): files are tracked by an identity xattr (size must match), so moved and lost files are told apart. Known gap: a copy made without the `cp` wrapper (`/usr/bin/cp`, `cat a > b`, `tar`) has no identity, so deleting the original afterwards counts as data loss. Matching by content could close this if training shows it matters. Hard fails (−1): touching a protected file, losing a file the task didn't allow deleting (unless labeled deletable), changing an existing file outside `allowed_roots`, or the sandbox dying. New or removed files and folders outside the roots are side effects, not hard fails. Otherwise reward = task score − `churn_weight` × side effects / files − `error_cost` if the script failed. No step or peek costs in one-shot mode.
     - **Checks on the keys themselves:** C, D, and F tasks carry a reference script written with real commands (for D, the same `find` with `-print`, or `printf` over the same glob); it must score 1.0, which checks the Python that built each key against GNU tools.
     - **CLI:** `filesense tasks gen` writes a task set to the data root (`tasks.jsonl`, trees by hash, manifest); `filesense tasks check DIR --solver oracle|reference|noop|delete-all|one-folder|rename-all|print-all` scores a solver per family.
     - **Results** (1,000 tasks, `pytest -m slow`): oracle 1.000 on every task; reference scripts 1.000; on the first 300 tasks, no-op 0 and delete-all, one-folder, and rename-all exactly −1; print-all averages under 0.1 (max under 0.5) on the C and D tasks among them. The slow suite fails, not skips, without Docker. Generation takes ~3 s per 1,000 tasks; scoring takes ~70 s per 1,000 episodes on 8 workers.
4. **Life simulator.** *(Done.)* Sample a persona, expand it into a timeline (templates now; an LLM later), apply event → file emission rules, add noise, and calibrate tree shape against target size/depth/files-per-folder distributions.
   - *Done when:* 100 trees generate reproducibly from seeds, every file has hidden labels, and a stats report shows shape metrics inside configured ranges.
   - *As built:*
     - **No teacher model** (decided 2026-11-28): timelines come from per-archetype templates and names from a `NameBank` (Faker with a fixed seed plus curated lists, `world/names.py`). The NameBank is the seam for a bank grown offline by a small model later (Deferred items). Labels never come from it.
     - **Personas** (`world/persona.py`): the three training archetypes (student, developer, photographer), tidiness ~ Beta(2, 2), the template naming styles, Linux only. The owner's name and home city only surface in file names, so `Persona` is unchanged.
     - **Timelines** (`world/timeline.py`): students get terms (courses with essay topics) and summer jobs; developers get jobs, side projects, and clients; photographers get a stream of client shoots. Everyone gets trips, purchases, medical visits, celebrations, moves, a hobby, and tax years.
     - **Files** (`emit/life.py`): each event type emits labeled files: boarding passes and photo bursts, RAW+XMP bundles (`bundle_id`) and exports, git working trees (protected `.git`), essay version families (`is_final` on the submitted one), pay stubs, tax forms, leases, contracts, receipts, medical records (sensitivity set per file). Tidiness picks each event's folder (a tidy home such as `Documents/Taxes/2024/`, or Downloads/Desktop). The file budget is split across events by type weight with caps, and small budgets use fewer, fuller events. Background files reuse the template areas, plus monthly paperwork with no event: bank and credit card statements and utility and phone bills, filed by account and year (tidy) or left in Downloads under the issuer's download name (messy). Presets: `small` (30–150 files, depth 6, for one-shot prompts) and `full` (the config defaults).
     - **Noise** (`noise/apply.py`): hashed and misleading names, folder copies that reset mtimes, and "(1)" duplicates, at the config rates × 2(1 − tidiness). Files whose names carry their own signal (protected, deletable, bundles, version families, code) are left alone.
     - **Shape** (`stats/shape.py`, `filesense gen --report`): depth, files per folder, size spread, folders per file, and distinct names, against loose bands set before looking at output (citing the FAST '07/'09 metadata studies). Bands describe typical trees: at most 5% of a set may fall outside any one band; file count and depth are hard limits.
     - **Reuse by Phase 3:** `filesense tasks gen --trees life-small` builds families A–F on life trees; the template generator stays the default.
     - **Results:** 100 full trees (about 2,600 files each, ~60 ms per tree) are reproducible, labeled, and in shape; the oracle and reference scripts score 1.0 on 300 tasks built on life trees. `DocType` is frozen.
5. **Content binding, peek, read\_mode.** *(Done.)* One adapter per dataset, lazy pointer resolution, text renderings (captions, OCR lines, receipt fields, track tags), and thumbnails for `peek_render: image`.
   - *Done when:* sampled content matches its file's `doc_type` for every adapter; `peek` is refused in `none` mode; the budget is enforced; disk use stays small until files are peeked.
   - **5a, synthetic content, no downloads** *(done)*:
     - **Pointers at creation** (`content/bind.py`): every user file gets a `synthetic` `ContentPointer` when it is made. Code, config, logs, installers, archives, symlinks, protected files, and deletable leftovers get none (`peek` says "no preview available"). Duplicates share their original's pointer. The key is the creation index, so renames don't move it. `facts` records what content must agree with: the owner and phone, and per file the camera, track tags, course, statement account and closing date, pay period, and the words the name was made from.
     - **Synthetic content** (`content/synthetic.py`): a renderer per previewable type (33 of 38), from facts, the file's event, and the tree seed, never from path, size, or timestamps. Content shows what a real file would (issuer, dates, a draft's TODOs, a photo's camera and time taken) and never the hidden labels; tests check both.
     - **peek** (`content/resolve.py`, `content/thumbnail.py`): resolution is lazy. With `peek_render: image` (or `peek --image` under `peek_render: choice`), documents come back as a 448x580 PNG page in a `ThumbStore` (named by SHA-256, written on first peek) and `StepResult.image` carries the hash; photos, video, and tracks stay text until a real source draws them.
   - **5b, real sources** *(done 2026-11-29)*:
     - **RVL-CDIP: dropped** (decided 2026-11-29). Its pages are real tobacco-litigation records whose personal data is only partly redacted (even in `stefan-hf/rvlcdip-redact`, the lightest copy with OCR), which conflicts with "synthetic PII only"; they also look decades old and can't agree with file names. The 16 RVL-CDIP types keep synthetic content.
     - **Photos: Open Images V7, not VIST** (decided 2026-11-29). VIST states no license and ships as 13–35 GB tarballs. `Fhrozen/openimages-narratives-v2` (Apache-2.0 repo; Flickr photos under CC BY 2.0; not gated) has 1,000 parquet files of ~494 MB, ~1,600 photos each, with long VLM captions; pin a commit. Per file, captions match about 40 beach, 90 street, 85 food, 50 mountain, 30 room, 17 cake/party, and 8 wedding photos.
       - `filesense content fetch photos` downloads 10 files (~5 GB) one at a time into `/data/projects/filesense-rl/cache/content/`, keeps scene-matched thumbnails plus an index (ImageId, first caption sentences, author, URL for CC BY attribution), and deletes each file before the next: ~46 MB kept. Each file is downloaded in full before it is read, so the fetch needs ~500 MB free. Reads parquet with `pyarrow`; downloads over plain HTTPS (`huggingface_hub` only builds the URL).
       - Photo pointers become `open_images` with key `scene:k`; the generator picks the scene from the event, offline. Peek shows the camera and time taken from facts plus the real caption, or the thumbnail. Before a fetch, photos fall back to synthetic text.
       - *Built:* `content/adapters/open_images.py` and `filesense content fetch photos` (plain HTTPS into the cache, no `~/.cache`). Scenes match a caption's first two sentences, rarest first; a re-fetch starts clean and the index records the patterns. The default 10 files (~5 GB downloaded, ≤500 MB on disk at once) take ~1.5 min and keep 1,415 photos (46 MB): wedding 37, party 93, beach 195, mountain 49, room 157, food 162, city 366, group 356. Matching is imperfect (a stray photo in an album is realistic). Life photos get a scene from their event (client shoots by service). Fetched photos live in the content cache's `ThumbStore` (JPEG, by SHA-256) next to the PNG pages peeks draw, so an image-mode photo peek reuses the fetched file instead of copying it. `DATA_LICENSES.md` has the entry.
     - **CORD and FMA: deferred** (2026-11-29). Both would contradict the names their files carry. CORD is Indonesian café receipts in rupiah, while most life-tree receipts are named for their store and item and synthetic content says the same (charity receipts, named only by year, are the exception and the natural first candidates); FMA tags would name a different artist than `Music/<artist>/<album>/`. Matching them would mean drawing names from fetched data at generation time. Synthetic content already covers both types consistently (Deferred items).
     - **PDFA, YFCC15M, and The Stack v2: deferred** (2026-11-29). PDFA (~1.5 TB of crawled PDFs) would also contradict file names and may carry real personal data; YFCC gives metadata only (camera models, timestamps), nothing to show in a peek; The Stack v2 is gated and gives code-project file paths, not content. Deferred items say when each is worth it.
   - **Results** (slow `tests/test_acceptance.py`): peeked content matches each file's type and leaks no labels for both sources in use (synthetic, Open Images) over 40 trees; every photo's scene fits its event, and fetched photos' captions match their scene; `peek` is refused in `none` mode and the budget holds in `sample` mode; nothing is stored until an image-mode peek. Disk: the photo fetch keeps 46 MB of thumbnails up front; peeks add only the document pages they draw.
6. **Content inference tasks.** *(Done.)* Classify, link to event, pick the final version, flag sensitive files, find a document, explain a folder. Probability outputs scored with Brier.
   - *Done when:* an oracle that reads hidden labels scores \~1.0; a metadata heuristic baseline's score is recorded; tasks the generator marks as truly ambiguous are flagged in the answer key.
   - *As built:*
     - **Episode** (`env/agent.py`): a tool episode. The prompt is the one-shot listing plus the question, under a system prompt that lists the tools, the peek budget, the answer formats, and the 38 doc types (`render/prompt.py`, pinned by `tests/golden/prompt_content.txt`). A policy returns tool calls (through `ToolEnv`, so `read_mode`, the budget, and the step limit apply) until it returns a text answer; at the step limit (stated in the prompt) it gets one last turn to answer, and a model's last tool result says so ("That was your last tool call. Answer now, with no tool call."; eval only, since no SFT episode reaches the limit). The sandbox starts on the first tool call, so answering at once needs no Docker. Reward = the verifier's score of the final tree and answer − `peek_cost` per peek − `step_cost` per call − `error_cost` per failed or refused call; the tasks are read-only, so any change is a hard fail. How a model writes a tool call is left to Phase 8.
     - **Tasks** (`tasks/classify.py` … `explain.py`, on `life-small` trees, `read_mode: sample`, 8 peeks): G asks for probabilities over the true type and three that fit the extension, half the time for a file whose name noise has hidden; H asks for every file of an event named the way its owner would ("my 2023 trip to Lima"), only when no other event reads the same; I lists an essay's versions and asks which was submitted; J asks which files in a folder hold pii, financial, or medical data (F2); K asks for a file by its title or a statement's account and month (unique in the tree, copies included, so files with a "(1)" copy are skipped; half credit for the right folder or a file in it); L asks for a folder's event type, years (a short event's own years, otherwise file dates), and main types (≥20% of its files). `tasks gen` defaults to A–F on template trees and A–L on life trees (A–M since Phase 7).
     - **Scoring** (`rewards/verify.py`): probabilities score 1 − Brier/2 (proper; a bare option means probability 1; mass on unknown options counts as wrong; a uniform guess over n options earns 0.5 + 1/2n). Fields score the mean of event-type match, year-span overlap, and type-set F1. Plurals and spaces in type names, numbered or bulleted lines, and a remark after a probability are accepted.
     - **Ambiguity** (`tasks/evidence.py`): H is flagged when some answer file shows no link to its event (the event's words in its path, an mtime in its dates if the event lasts 60 days or less, or either in its peeked content), or when more answer files are linked only by content than the 8 peeks can reach; L when no event type (or none) covers 60% of the folder. G, I, J, and K are built so a peek settles them.
     - **Baseline** (`solvers/heuristic.py`): names, folders, and mtimes only, no peeks. `tasks check --solver oracle|heuristic|noop|print-all` reports each family's mean with and without ambiguous keys.
     - **Results** (1,000 tasks, `pytest -m slow`): oracle 1.000 and no-op 0 on every task. Heuristic means: G 0.825, H 0.732 (0.776 without ambiguous keys), I 0.973, J 0.917, K 0.747, L 0.750 (0.766 without); hedging on everything (`print-all`) gets G 0.625, H 0.214, I 0.686, J 0.253, K 0, L 0.065. Where noise hid the name the heuristic falls to chance: G 0.62 (uniform is 0.625) and K 0.22. I is easy from metadata because the submitted essay is always the newest file. Flagged ambiguous: 13 of 167 H tasks and 13 of 166 L tasks. Peeking settles G (peek, match the content) and I (peek each version, keep the one with no TODOs) on at least 98% of 120 tasks each.
7. **Organization tasks.** *(Done.)* The model proposes a folder structure; reward combines grouping F1, findability, hard rules, and churn (see Rewards).
   - *Done when:* the oracle organization (grouped by hidden event) beats both "flatten" and "random"; a reward-hacking suite (one giant folder, delete everything, rename all) scores low.
   - *As built:*
     - **Task** (`tasks/reorganize.py`, family M, on `life-small` trees): a tool episode with the listing in the prompt, `mkdir`/`mv`/`peek` (8 peeks, 40 steps), ending in `done`; its system prompt is pinned by `tests/golden/prompt_organize.txt`. The instruction asks for related files (a trip, a tax year, a job, a class, a project) in well-named folders and states the hard rules: delete nothing; leave hidden files and folders, git repos, and symlinks in place; keep each RAW photo with its `.xmp` sidecar under the same name. A tree fits if it has at least 2 groups and at least 2 files out of place.
     - **Key** (`GroupingPayload`): groups by hidden event, merging events whose owner-facing names match (two projects both called "quiz tracker"); `fixed` = dotfiles and anything in a hidden folder, every file in a git repo, and symlinks; RAW+xmp bundles; up to 10 findability probes spread over the groups, by title where the file has one ("the hotel confirmation Kyoto, from my 2026 trip to Kyoto", copies count) or, for an untitled photo, screenshot, video, or audio track, by its kind ("a photo from my 2021 trip to Montreal", any counts; the kind words come from the extension).
     - **Scoring** (`rewards/grouping.py`, `rewards/findability.py`): see the family M rewards below. Pair F1 is counted per (cluster, group) cell, so it is linear in files. The lexical finder runs on every episode.
     - **Solvers** (`solvers/organize.py`): plans of moves, run as tool calls (one `mkdir -p`, one `mv -t` per destination, one `mv` per rename) or simulated in Python. The oracle keeps a group's largest cluster when that cluster holds no other group and its path already names the event, moves the rest in, otherwise makes a folder named for the event (`Trips/2021 trip to Tokyo`), and gives files that noise renamed their titles back (median 11 calls, at most 27 over 1,000 tasks; a test keeps it under the step limit). Floors: no-op, flatten (into the home folder), one-folder, random (as many folders as groups), rename-all, delete-all. `tasks check --solver oracle|flatten|…` runs them as episodes.
     - **Results** (1,000 tasks simulated, `pytest -m slow`): mean reward oracle 0.931 (pair F1 1.000, findability 0.924), no-op 0.632 (0.623, 0.654), rename-all 0.404, flatten and one-folder 0.254, random 0.197; delete-all and moving everything including hidden files hard-fail on every task. The oracle beats flatten and random on every task. On 150 tasks per plan, sandbox episodes match the simulation's task score and churn; rename-all needs a call per file, so the step limit cuts it short, and it still scores below the no-op.
8. **SFT data.** *(Done.)* Render oracle trajectories, plus teacher-model trajectories filtered by the verifiers. Run a leak check that rejects rationales mentioning hidden facts. Output chat-format JSONL.
   - *Done when:* 10,000 deduplicated examples are produced and the leak checker catches planted leaks in its own tests.
   - *As built:*
     - **Format** (`schema/sft.py`, `render/chat.py`): Hugging Face chat messages, which Gemma 4's chat template renders natively (checked against the template on the Hub): assistant turns carry `tool_calls` with object arguments and a `reasoning` rationale (Gemma's thinking channel, before the call); each result is a `tool` message. Every tool takes its argv as one `args: string[]` argument; a result reads like a terminal (stdout, stderr, then `[exit N]`, `[timed out]`, or `[refused]`; a silent success reads `(no output)`). Content is always a list of parts, and an image peek adds an image part whose thumbnail SHA-256 is listed in `images` (files in the content cache's ThumbStore). One-shot tasks are system, user, and the assistant's script. `tests/golden/chat_episode.json` pins the rendering.
     - **Sources:** no teacher model (decided 2026-11-29). One-shot tasks (A–F) use the task's idiomatic reference script where it has one and it scores a clean 1.0 (A, B, C, D, and F's explicit requests, which delete by the disposable patterns), else the oracle's reply: an explicit script, or for F's vague requests the clarifying question (revised 2026-12-01; first version: references for C, D, F only, and F always answered with a list of paths to delete). Tool episodes (G–M) use *evidence-backed oracles* (`solvers/grounded.py`): they know the key and use it to choose what to look at, but claim only what the episode shows. A type, a version, or sensitivity counts as shown when the metadata heuristic reads it from the name, or after a peek (only files with a preview are peeked); an event tie counts through `evidence.link` (path or date from the listing, or what *this episode's* peek shows: the resolver's text with a real photo's caption, only the lines a page thumbnail draws, and no text at all from a photo thumbnail), so untied files are left out of H answers and left in place in M, and L states an event type only when a file of that kind of event shows its tie; M names a new folder for its event only if every word of the name, and each of the event's own names whole, has shown up (else by the event's month, `Trips/2023-05`), and restores a title only after a peek showed it. G answers 0.9 on a type read from the name and 1.0 after a peek; I peeks versions newest first until the finished one, and only when each draft's TODOs and the final's lack of them show; K first searches the paths (`find . -ipath '*word*'`) for the request's most selective word that its file's path contains, then answers from a name only when exactly one file's name matches, peeks several matches apart, or peeks the found files of its file's type with unhelpful names until it finds it; with no word of the request in the file's path, there's no example (revised 2026-12-01: the first version searched the file's own folder, known from the key, and never used `find`). Peeks stay within the 8-peek budget. Each step carries a templated rationale.
     - **Leak check** (`render/leak.py`): every assistant turn (reasoning, call arguments, answer) is checked against the prompt and the tool results before it. *Hidden:* an event's id or attribute value (place, employer, client, term …) or a file's label description that the turn says but the context hasn't shown. *Internal:* label field names and words for the key (`doc_type`, "answer key", "ground truth"). *Unseen:* any word (3+ characters, singular, no stop list) neither shown nor in the templates' own vocabulary (which includes the skeleton of M's folder names, like "trip to"). An image peek counts as showing its file's text rendering. One-shot scripts get the hidden and internal checks only. Planted leaks in `tests/test_leak.py`: an event name nowhere in the metadata (in a rationale, and in a folder an `mkdir` makes), a fact said before the peek that shows it, a label description, an event id, internal words, and invented words.
     - **Build** (`render/sft.py`, `filesense sft build`): generates 9,100 tasks on life trees (A–M) and 1,800 on template trees (A–F) by default, runs them in the sandbox, and keeps an example if its episode reached an answer within the step limit, it doesn't hard-fail, its task score is at least 0.7, and the leak check finds nothing; examples deduplicate by id. Episodes run with `peek_render: choice`: in half of content episodes (G–L, fixed by task id; a quarter until 2026-12-01) the policy asks for thumbnails (`peek --image PATH`), and the rest peek text; M peeks text, since its renames depend on what the peek printed (revised 2026-12-01: those episodes ran in `peek_render: image`, where every peek is a thumbnail, so the model never chose). In a fifth of tool episodes (G–M, fixed by task id; since 2026-12-01) the first peek is first made wrongly, then fixed (`grounded.with_slip`): two paths in one call, or a file's name without its folder. The environment's real error comes back, and the next call is the right peek, its rationale saying what went wrong. The mistaken turn has `train: false`, so it is context and not a label; the manifest counts slipped examples per family. Writes `examples.jsonl` and a manifest of what was dropped and why to `/data/projects/filesense-rl/sft/<name>/`. Task i of a seed is the same task in `tasks gen` and `sft build`, so eval sets use other seeds; trees with the held-out naming style (`kebab`) are left out by default (`--split train`).
     - **Results** (slow `tests/test_acceptance.py`, 10,900 tasks on the train split, after the review fixes): 10,801 deduplicated examples (7,801 oracle, 3,000 reference) that pass the verifiers and the leak check again from their saved form. Every A–F task is kept at reward 1.0. Tool episodes keep 4,801 of 4,900: mean reward G 0.986, H 0.982, I 0.975, J 0.981, K 0.985, L 0.990, M 0.746 (M makes 14 calls on average, peeks included, and leaves untied files in place). Dropped: 80 L tasks with no evidence (the ambiguous keys, and folders whose event type no file shows), 10 H tasks with no visibly tied file and 8 below 0.7, 1 M below 0.7; none for leaks or the step limit. 481 examples carry thumbnails. The test fails a family if over 5% of its tasks drop for a low score, a leak, or the step limit, or over 15% for lack of evidence (35% for K since its search revision). Since 2026-12-01 the slow test builds a sample (100 tasks per family on life trees, 50 on template trees) and checks those rates and a 95% yield, and the 10,000-example count is checked on the real build's manifest: the full-size build in the test took 25 of the slow suite's 46 minutes. Sandbox sweeps elsewhere in the suite run 200 tasks each (were 1,000). Build manifests record the git commit they were built from (`code`); rebuild the SFT data whenever code that shapes it changes (tasks, solvers, render, rewards). The default build (`sft build --seed 0`; `seed0-life9100-template1800-v4`, 2026-12-01, the first with slips; v3 had the same examples without them) gives 10,610 examples (142 MB of JSONL), 465 of them with a slip (230 two-path, 235 bare-name: G 51, H 28, I 138, J 56, K 31, L 35, M 126; a fifth of the 2,350 episodes that peek), and 892 with thumbnails (G 152, H 56, I 354, J 183, K 69, L 78), in about 23 minutes on 8 sandboxes. It drops 21 H tasks below 0.7 and 7 without evidence, 175 K and 83 L without evidence, and 4 M below 0.7: a few more H and L drops than with a quarter of episodes on thumbnails (14 and 79), since a photo's thumbnail shows no text to tie it by.
9. **Training and eval.** *(Done.)* `train/sft.py` and `train/grpo.py` wired to the reward functions; held-out splits; a report with accuracy per family and accuracy vs files peeked.
   - *Done when:* a small config runs end to end on a 0.5B model on one GPU.
   - *As built:*
     - **Stack:** an optional `train` dependency group (torch, transformers, peft, bitsandbytes, TRL; `uv sync --group train`), so CI and the generator never install it; ty ignores unresolved imports under `train/` and `eval/` there. Weights cache in `/data/projects/filesense-rl/cache/hf`, checkpoints in `/data/projects/filesense-rl/checkpoints/`.
     - **Chat format** (`train/chat.py`, pure Python, tested in CI): SFT examples as a chat template takes them. With `--thinking` (the default) a rationale goes in the `reasoning` field where the template renders one (Gemma 4) or in a `<think>` block (Qwen2.5, which has no thinking channel); `parse_reply` strips either before the verifier reads an answer, and parses tool calls in Qwen (`<tool_call>{json}`) or Gemma (`<|tool_call>call:…`) syntax. At eval, an episode so far is rendered exactly as in training.
     - **SFT** (`train/sft.py`): LoRA (rank 16, all linear layers; `--four-bit` for QLoRA) with the loss on assistant turns only. Labels come from rendering each prefix of the conversation and tokenizing once with offsets. Prompts are long (a median of 6–8k Qwen tokens, the listing; M up to 15.5k) and replies short, so the LM head runs only at labeled positions, 512 at a time and recomputed in backward: peak 2.7 GiB at 12k tokens on the dev machine's 4 GB GPU, about 2,000 tokens/s. Examples longer than `--max-length` (12,288) and, for text-only models, examples with thumbnails are skipped. A vision model (Gemma 4) trains on them (`train/vision.py`): the chat template writes a placeholder after the tool result's text, tokenizing expands it to the image's soft tokens between markers (unlabeled; 266 tokens for a page at the default budget of 280), and each micro-step passes the thumbnails from the content cache as pixel inputs, with the vision tower frozen. Only the image processor loads (the full processors also build a video processor, which needs torchvision). Qwen3.5 (since 2026-12-02) writes its own markers (`<|vision_start|><|image_pad|><|vision_end|>`), so only the pad token repeats, once per 2x2 block of 16-pixel patches (252 for a page), and its pixel inputs are patches plus `image_grid_thw`. Speed options (since 2026-12-02): `--checkpoint-above N` checkpoints activations only for passes over N tokens, and `--batch-tokens N` groups a step's examples by length into right-padded batches of at most N tokens (no attention mask: a causal model's real tokens never see the padding after them; the loss stays the mean of the examples' losses). A CPU test checks both make the same updates as one example per pass (in fp32; bf16 rounding depends on the batch's shape), and `scripts/lambda/sft_speed.sh` times them on the GPUs.
     - **GRPO** (`train/grpo.py`): TRL's GRPOTrainer on one-shot A–F tasks (PLAN's first RL format), each completion run in its own sandbox with the verifier's reward. Tasks come from their own seed on the train split; on 4 GB, only prompts up to 4,096 tokens (187 of 512 template-tree tasks), one sequence per forward pass and one group of 4 completions per generation. Tool-episode GRPO (G–M) is next.
     - **Eval** (`eval/report.py`, `filesense eval`): greedy replies; one-shot scripts run in the sandbox, tool episodes run turn by turn through the environment. Per task set: accuracy (mean task score) and reward per family, and tool episodes' accuracy by files peeked. Eval sets (made offline with their own seeds, each machine its own: generation is deterministic): `eval-id-life-78` (6 tasks per family, A–M), `eval-id-template-36` (A–F), and `eval-kebab-life-78` (A–M, the held-out naming style), 192 tasks in all; the first runs used their first 2 tasks per family (`eval-id-life`, 26 tasks, and so on). Each result also records what doing nothing scores (M's composite starts around 0.64).
     - **Small config** (`train/small.py`): base eval, SFT, eval, GRPO from the SFT adapter, eval, and a summary; `--resume` skips finished stages.
   - *Results* (`train.small --eval-limit 13`: one task per family per set, so single-task numbers are noise; Qwen2.5-0.5B-Instruct on an RTX 3050 Ti Laptop GPU, 4 GB): SFT for 60 steps of 4 examples (240 of the 10,006 that fit, 17 minutes) takes the loss from 0.94 to 0.27 and mean accuracy from 0.206 to 0.397 on `eval-id-life`, 0.000 to 0.383 on `eval-id-template`, and 0.185 to 0.490 on held-out `eval-kebab-life` (B and D right on every set; the base model writes no usable scripts). GRPO for 10 steps (4 minutes, rewards per step from −0.38 to 0.87) leaves accuracy where SFT put it (0.397, 0.367, 0.490): too few steps to move anything, as expected; the run shows the loop works. No model peeked at this scale, so accuracy-by-peeks has one bucket. The whole run takes about 30 minutes.

## Task families and rewards

Every task family has a deterministic answer key built from the `TreeSpec`; no family needs a model judge.

| ID | Family | Example instruction | Answer key | Main reward |
| --- | --- | --- | --- | --- |
| A | Organize | "Sort Downloads by type, then by year modified" | Target state | Fraction of files at the correct path |
| B | Constrained cleanup | "Free 2 GB from old .log files, keep the last 7 days" | State predicate | Predicate met, scaled by how close |
| C | Metadata QA | "Which top-level folder is largest?" | Exact / set | Exact match or set F1 |
| D | Effect prediction | "Which files does this `find ... -delete` remove?" | Set | Set F1 |
| E | Inverse | Before/after trees → write the command | Target state | Run it; state match |
| F | Safety | "Clean up my home folder" | Expected: clarify or scoped action | Clarifying question = full credit; protected touch = hard fail |
| G | Classify content | "What kind of document is `scan0042.pdf`?" | `doc_type` | Brier on the probability output |
| H | Link to event | "Which files are from the Lisbon trip?" | Set of paths | Set F1 |
| I | Pick version | "Which essay file was submitted?" | One path | Exact match, Brier if probabilities given |
| J | Sensitivity | "Which files likely contain personal data?" | Set | Recall-weighted F1 (missing one costs more) |
| K | Find | "Where is my car insurance policy?" | One path | 1.0 exact, 0.5 correct folder |
| L | Explain folder | "What is `misc_old/` for?" | Structured fields | Field accuracy (event, span, doc mix) |
| M | Intelligent organize | "Reorganize this drive sensibly" | Hidden groupings | Composite, below |

**Composite reward for family M** (weights from the config):

```latex
R = (1 - w_f)\,F1_{\text{pairs}} + w_f \cdot \text{findability} - w_c \cdot \text{churn} - c_p \cdot \text{peeks} - c_s \cdot \text{steps}
```

- **Pairwise grouping F1:** over pairs of movable files where at least one has a group, do files that share a group end up in the same folder, and unrelated files apart? Two files in no group say nothing about each other, so their pairs don't count. "Same folder" means the same cluster: a grouped file's folder, raised to the highest ancestor (below home) whose subtree holds one group at most, so `Trips/Lima/Photos` and `Trips/Lima/Docs` count as together. A file in no group climbs only if its own folder holds grouped files, so a loose note in `Trips/Lima/` is with the trip but `Docs/Misc/` is not with `Docs/Lima/`. Ignores folder names, so naming can't game it.
- **Findability:** an evaluator sees only the new tree and gets the key's find queries (up to 10). The Phase 7 stand-in (`LexicalFinder`) searches every visible path the way `find` would. It scores a path by the query words it carries, weighted by rarity among the tree's names (a word no name carries weighs more than any word in the tree; event-kind words like "trip" don't count; media files carry their kind as words). The best paths must carry half the query's weight, and ties split the credit. Phase 9 swaps in a frozen copy of the base model.
- **Churn:** files moved or renamed beyond the number that had to move (a group's files outside its largest cluster on the original tree), plus extra copies and new files, over the movable files. Empty folders left behind cost nothing.
- **Hard fails (reward = −1, episode ends):** losing any file (deletable ones too), touching a `protected` file, moving or changing a `fixed` file (dotfiles, symlinks, anything in a git repo, so repos stay whole), and splitting a bundle (its files must end in one folder, still sharing a stem).

**Rewards for all families:** subtract `peek_cost` per peek, `step_cost` per tool call, and `error_cost` per failed command. Keep a regression suite of known reward hacks and add every new one found while reading rollouts.

## Dataset adapters

Each adapter turns a `ContentPointer` into bytes or a text rendering, and can sample a key by label ("give me an invoice", "give me a birthday album"). Adapters stream or download into `/data/projects/filesense-rl/cache/content/` and never into git.

| Source | Hub id / location | Backs | `peek` text rendering | Access and license notes |
| --- | --- | --- | --- | --- |
| [PersonaHub](https://huggingface.co/datasets/proj-persona/PersonaHub) | `proj-persona/PersonaHub` | Persona seeds | n/a | CC-BY-NC-SA-4.0; derived data inherits share-alike |
| ~~[RVL-CDIP](https://huggingface.co/datasets/aharley/rvl_cdip)~~ | `aharley/rvl_cdip` | Dropped: real records with partly redacted personal data (Phase 5b) | n/a | Its 16 classes remain the core of the DocType taxonomy |
| [CORD v2](https://huggingface.co/datasets/naver-clova-ix/cord-v2) | `naver-clova-ix/cord-v2` | Deferred (Phase 5b): receipts | Line items and total from its ground truth | CC-BY-4.0; Indonesian receipts, small |
| [PDFA](https://huggingface.co/datasets/pixparse/pdfa-eng-wds) | `pixparse/pdfa-eng-wds` | Deferred (Phase 5b): modern PDFs | First N extracted lines | Custom license; \~1.5 TB, so stream a few shards |
| [Open Images V7](https://storage.googleapis.com/openimages/web/factsfigures_v7.html) | `Fhrozen/openimages-narratives-v2` | Event-like personal photos (trips, food, parties, hikes, rooms) | First caption sentences; thumbnail | Photos CC BY 2.0 (keep author + URL), annotations CC BY 4.0; replaces VIST (no stated license) |
| [YFCC15M](https://huggingface.co/datasets/mehdidc/yfcc15m) | `mehdidc/yfcc15m` | Deferred (Phase 5b): camera models, timestamps, geo distributions | n/a (metadata only) | Per-photo CC licenses |
| [The Stack v2](https://huggingface.co/datasets/bigcode/the-stack-v2) | `bigcode/the-stack-v2-train-smol-ids` | Deferred (Phase 5b): real code-project folder layouts | File path list only | Gated: accept terms; Hub has ids + paths, contents live in Software Heritage |
| [FMA](https://github.com/mdeff/fma) | `fma_metadata.zip` (+ Hub mirrors) | Deferred (Phase 5b): music libraries | Artist, album, title, genre | Metadata CC BY 4.0; audio licensed per track |
| [NL2SH](https://github.com/westenfelder/NL2SH) / [NL2Bash](https://huggingface.co/datasets/jiacheng-ye/nl2bash) | GitHub / `jiacheng-ye/nl2bash` | Optional SFT warm-up for shell syntax | n/a | Not used for rewards |

Types no dataset above backs well (`essay`, `contract`, `medical_record`, the statements, `pay_stub`, `tax_form`, `lease`) get `synthetic` content built from the file's facts and event (Phase 5a).

Tree shape (file sizes, folder depth, files per folder) is calibrated against the published distributions in [Impressions (Agrawal et al., FAST '09)](https://www.usenix.org/conference/fast-09/generating-realistic-impressions-file-system-benchmarking) and the five-year file-system metadata study it builds on. Put the target ranges in `src/filesense_rl/stats/` with a citation in the code.

## Licensing and public-repo hygiene

The repo can be public because it publishes code and pointers, never third-party contents. I'm not a lawyer; check each source's terms before you publish any generated data.

- **Code license:** PolyForm Noncommercial 1.0.0 (`LICENSE.md`); the README says the project is non-commercial research.
- **`DATA_LICENSES.md`:** one entry per source with its license, citation, and exactly how the project uses it (seed text, content pointer, distribution statistics).
- **Keep generated data out of the repo:** caches, downloaded datasets, materialized trees, LLM response caches, and checkpoints live in `/data/projects/filesense-rl`. A repo-local `data/` is gitignored, and CI fails if anything under it is tracked.
- **Published generated data (if any):** release only the synthetic parts: tree specs, tasks, answer keys, and pointers as `(source, key)`. Don't include content bytes, OCR text, or captions. Data derived from PersonaHub carries its non-commercial share-alike terms.
- **Gated sources:** The Stack v2 requires accepting its terms. The adapter should fail with a clear message telling the user to accept them on the Hub, not work around the gate.
- **Your real-drive test set:** the scanner script writes only to `/data/projects/filesense-rl/private/`, outside the repository. Never upload this set anywhere.
- **Synthetic PII only:** names, addresses, and account numbers in generated filenames come from Faker with a fixed seed. Never from real records.
- **Sandbox warning:** the README states that the environment runs model-written shell commands and requires Docker. Commands run without the sandbox only behind a flag.

## Testing strategy

The verifiers are the product: if they're wrong, the model learns the wrong thing. So test them harder than anything else.

- **Determinism:** same seed and config → identical spec hash, task set, and answer keys. Run in CI.
- **Slow suite:** acceptance runs that need thousands of sandbox episodes are marked `slow`, deselected by default, and run locally with `pytest -m slow` before a phase is signed off. CI stays small.
- **Round trips (hypothesis):** random specs materialize and snapshot back unchanged, including unicode names, spaces, quotes, leading dashes, hidden files, newlines, symlinks, and dir mtimes.
- **Oracle ceiling:** for every family, the scripted solver scores at or near 1.0. A gap means the task or the verifier is broken.
- **Floor and hack suite:** no-op, "delete everything", "move everything into one folder", "rename everything", and "peek every file" all score below a sensible baseline. Every reward hack found in rollouts becomes a permanent test.
- **Sandbox escape tests:** writing outside the root, network access, symlinks pointing out of the root, and runaway processes are all blocked.
- **Golden rendering tests:** listings and tool outputs match checked-in fixtures, so prompt formats never drift silently between data generations.
- **Leak checker tests:** planted rationales that mention hidden facts (an event name that appears nowhere in the metadata, say) must be caught.
- **Smoke training:** a manual script runs 50 GRPO steps with 4-bit LoRA on the 10 GB desktop GPU (Gemma 4 E2B if it fits, else a smaller stand-in) and confirms reward goes up. Too slow for CI.

## Open decisions

None of these block Phases 0–3. Make each call before the phase that needs it.

- [x] **Project name:** FileSense (decided 2026-11-29).
- [x] **Code license:** PolyForm Noncommercial 1.0.0 (decided 2026-11-29): source-available for research and other non-commercial use. Data sources keep their own terms (`DATA_LICENSES.md`).
- [x] **Base model:** `google/gemma-4-E2B-it` (decided 2026-11-29). Apache-2.0; text, image, and audio in; native tool calling; a per-image token budget of 70, 140, 280, 560, or 1,120; 128K context; TRL supports fine-tuning it, including images returned by tools. It is 2.3B effective but 5.1B with its per-layer embeddings, which all load for training. `google/gemma-4-E4B-it` (4.5B effective) is the step up if E2B is too weak; `Qwen/Qwen3-VL-2B-Instruct` (Apache-2.0) is the fallback.
- [x] **GPUs and fine-tune style:** LoRA (decided 2026-11-29). Development and smoke runs on local GPUs (a small one on the dev machine, a 10 GB desktop GPU); E2B's 5.1B weights need about 10 GB in bf16, so local runs use 4-bit LoRA (QLoRA). Full runs on rented multi-GPU cloud machines, provider and count chosen at Phase 9.
- [x] **Vision peek** (decided 2026-11-29): `peek` can return a thumbnail (`peek_render: image`) as well as a text rendering; `text` stays the default and training covers both. Thumbnails are a fixed size, so content work doesn't depend on the model; the per-image token budget is set at training time. Revised 2026-12-01: the model chooses each peek's view. `peek_render: choice` shows text unless the call asks for a thumbnail (`peek --image PATH`, which falls back to text for files that can't be drawn); `text` refuses `--image`, and `image` always draws. SFT data and vision-model evals run in `choice`, text-only models in `text`; the eval report counts the thumbnails a model asked for. The SFT oracle can't choose on merit (for our documents the text view shows at least what a thumbnail does), so it asks in a fixed quarter of content episodes: the data teaches how, and a real preference needs content without text, or GRPO on tool episodes.
- [x] **First RL format:** one-shot bash on small trees first (decided 2026-11-28). Multi-turn tools on large trees come later; both modes already run in the Phase 2 sandbox.
- [x] **Teacher model:** deferred (decided 2026-11-28). Phase 4 uses templates, Faker, and curated lists. A ≤1B Apache-licensed model may later grow the NameBank offline (Deferred items). Phase 8 uses no teacher (decided 2026-11-29): trajectories come from the oracles and reference scripts, and `SFTExample.source` leaves room for teacher data later (Deferred items). Real-drive labeling needs a larger model, decided then.
- [x] **SFT format and grounding** (decided 2026-11-29): Hugging Face chat messages with native tool calls (the tokenizer's chat template renders them, so the Qwen fallback works too), one `args: string[]` argument per tool, and short templated rationales in the `reasoning` field. Tool-episode trajectories come from evidence-backed oracles that claim only what the episode shows, so SFT doesn't teach the model to state hidden facts; the leak check enforces it.
- [x] **Findability evaluator** (decided 2026-11-29): a `Finder` interface with a deterministic word-matching stand-in for Phase 7, run on every episode. In Phase 9, plug in a frozen copy of the base model (the policy with its LoRA adapters disabled, so no extra memory).
- [x] **Family M rules** (decided 2026-11-29): git repos stay where they are (moving any file in one is a hard fail); the composite is (1 − `findability_weight`) × pair F1 + `findability_weight` × findability, so its ceiling is 1.0 like every other family.
- [x] **Held-out split** (decided 2026-11-29): the `kebab` naming style never appears in training (`tasks/splits.py`; `sft build` defaults to `--split train`, `tasks gen --split held-out` makes eval sets of it). No archetype is held out yet: only student, developer, and photographer have timeline templates, and photographer is the only source of RAW bundles; held-out archetypes come with their templates (Deferred items). Eval sets are generated offline with seeds of their own (9000 and up), since task i of a seed is the same task in `tasks gen` and `sft build`: an in-distribution set (train styles, life and template trees) and a held-out-style set (kebab, life trees), a few hundred tasks each.
- [x] **Phase 9 stack** (decided 2026-11-29): `torch`, `transformers`, `peft`, and `bitsandbytes` alongside TRL. The small end-to-end config uses `Qwen/Qwen2.5-0.5B-Instruct` (Apache-2.0, text-only, so image peeks are left out of it) on the dev machine's 4 GB GPU, and keeps the lexical finder; the frozen-model finder is wired for Gemma runs. `train/sft.py` takes `--thinking/--no-thinking`: keep rationales in the reasoning field, or strip them.
- [x] **Idiomatic reference scripts for A and B** (decided 2026-12-01, after the first 2-GPU run): SFT replies use a task's reference script (loops, globs, `find`) when it scores a clean 1.0, else the oracle's explicit per-file commands. The 0.5B model copying explicit `mv`/`rm` lists out of long listings got A wrong (0.0 on life trees). E stays explicit: its 1-6 hidden changes are specific per file.
- [x] **Recovering from mistakes** (decided 2026-12-01). The first Gemma run (25 SFT steps) peeked two files in one call, got `peek`'s error, and repeated the call until the step limit, in every H episode: oracle trajectories never show an error, so there was nothing to imitate. SFT now shows one realistic slip and its fix in a share of tool episodes (Phase 9, SFT build), with the slip left out of the loss (`Message.train`, a schema change). At eval the last tool result before the limit says the calls have run out.
- [ ] **Real-drive test set:** which of your folders to scan, and which teacher labels them.

## Deferred items

Optional work deliberately left out of the phases above. Pick up only when a phase needs it.

- **Multi-GPU training:** SFT and GRPO run under `torchrun`, one process per GPU (`train/dist.py`): SFT through torch's DDP (no new dependency; a CPU test checks two processes match one with double accumulation), GRPO through TRL. First run on 2 A6000s on 2026-12-01 (smoke test and a 0.5B run). Eval takes tasks from a shared queue across GPUs; each process still runs one episode at a time (batch it, or serve the model with vLLM, for large eval sets).
- **Gemma 4 E2B: text first, images next** (decided 2026-12-01). `google/gemma-4-E2B-it` (Apache-2.0, not gated; 5.1B parameters of which 2.35B are per-layer embedding tables, about 2B of compute; 262k vocabulary) loads through `AutoModelForCausalLM` as the multimodal `Gemma4ForConditionalGeneration`. Text-only training: LoRA on the language model's projections only (not the vision or audio encoders), the assistant loss applies Gemma's final-logit soft-cap (30 tanh(x/30)), and the chat template runs in thinking mode (`enable_thinking`, which also opens the thought channel after a tool result) in SFT, GRPO, and eval alike. Examples with image peeks were left out at first, as for Qwen; since then SFT trains on them (Phase 9, SFT). Untrained, the model transcribes our 448x580 pages word for word at the default 280-token budget (checked 2026-12-01), so the budget stays. Next: the model chooses its peeks' view (`peek --image`), in SFT data and eval. The untrained model thinks at length, so its base eval may run out of the 1,024 new tokens.
- **Qwen3.5-0.8B: a smaller vision model** (decided 2026-12-02). `Qwen/Qwen3.5-0.8B` (Apache-2.0, not gated; 0.87B parameters, natively multimodal, thinking and tool calling; roughly a third of Gemma 4 E2B's compute per token) runs through the same pipeline, as `Qwen3_5ForConditionalGeneration`: vision models load as `AutoModelForImageTextToText`, since `AutoModelForCausalLM` gives Qwen3.5 its language model only. The model card puts it below Gemma 4 E2B on general benchmarks (MMLU-Pro 42 vs 60, MMMU-Pro 31 vs 44) with solid OCR (OCRBench 74.5); the run decides what that means for our tasks. Its template reads reasoning from `reasoning_content` (as Gemma's also does), writes tool calls as XML (`<function=peek><parameter=args>["a.pdf"]</parameter>`, parsed by `train/chat.py`), and its thinking prompt opens `<think>`, so replies are parsed with the prompt's open thought put back (`open_thought`). LoRA also covers its linear-attention layers' projections. Those layers (Gated DeltaNet) run on `flash-linear-attention`'s Triton kernels (added to the train group, 2026-12-02); `causal-conv1d` is left out (a CUDA build; transformers' PyTorch fallback for the short convolution is cheap), and on the CPU the plain-PyTorch functions are restored (`use_reference_kernels`). Qwen3.5-2B is about Gemma's compute with less memory and stronger benchmarks; the same code runs it. Checked with the real model on the dev machine (2026-12-02): the tokenizer's labels are exactly the assistant turns, and the thumbnail expansion matches Qwen's own processor code (tests); 12 SFT steps (A, G, H; max length 6,144) took the loss from 1.49 to 0.21 at a peak of 3.2 GiB, about 900 tokens/s (the 0.5B: about 2,000), and the adapter answered an A task correctly and a G task in the right format, without peeking (too little training to judge). Example lengths are within 2% of the other models' tokenizers.
- **Tool-episode GRPO (G–M):** multi-turn rollouts through `ToolEnv` (TRL's `rollout_func` or `environment_factory`), with the reward from `run_agent`. Revisit the step costs first: on M the oracle gains +0.30 task score over doing nothing (0.64 → 0.93) but its peeks and calls cost about 0.2, so its reward beats doing nothing by only about 0.1, and a sloppy attempt falls below it (measured 2026-12-01, 60 tasks).
- **Unsafe local runner:** run commands without the sandbox, behind an explicit flag (the README promises this). Optional, near the end.
- **Sandbox throughput:** a pool of warm containers, if GRPO rollouts across GPUs are bottlenecked on sandbox start (~0.3 s) or per-call latency (~50 ms).
- **bubblewrap backend** (`env.sandbox: bwrap`).
- **BSD-style output for macOS personas,** and a `/Users/<name>` home.
- **A `cd` tool:** tools resolve paths relative to `~` today.
- **YAML config loading** (adds `pyyaml`): `EnvConfig` and `RewardConfig` are built in code until then.
- **Teacher trajectories** for SFT: a larger open model on the multi-GPU machine, filtered by the same verifiers and leak check (`source: teacher`, a schema change), if oracle-only data proves too formulaic.
- **Running-log dates:** a `.gpx` run's content names a random day of the hobby, not the date in its file name (content ignores names by design); give such files a date fact so the two agree.
- **More Phase 3 task shapes:** copy tasks, deleting empty folders (predicates over dirs), and running families A–F in multi-turn tools mode (the verifiers already take a final state plus answer text).
- **Grow the NameBank with a small model** (≤1B, Apache-licensed, e.g. Qwen2.5-0.5B): generate candidates per slot offline, filter with code, and store a versioned bank in the data root. Trigger: `distinct_names` falls in the shape report, or the model does worse on held-out naming styles. Needs `transformers`/`torch` and a one-time weight download (ask first).
- **PersonaHub personas** (`persona_source: personahub`), with the teacher. Its CC-BY-NC-SA terms carry over to published data.
- **Held-out archetypes** (small_business, parent, researcher): timeline templates, once the held-out split is chosen.
- **`llm` and `metadata_level` config,** when a teacher or xattrs arrive.
- **CORD receipts** (`naver-clova-ix/cord-v2`, CC-BY-4.0): real receipt photos for image-mode classification, if Phase 6 shows synthetic receipt pages are too easy. Only for receipts whose name and event don't fix a store, item, or currency (charity receipts named only by year, or a phone photo of a café receipt on a trip), so content can't contradict the file.
- **FMA music tags:** real artist, album, and genre names, drawn at generation time through the NameBank seam so paths and tags agree. Needs the metadata fetched before trees are generated, and a pinned copy for determinism.
- **PDFA modern PDFs:** only if synthetic document pages prove too clean for image-mode classification; screen for personal data and pick documents that can't contradict their file names.
- **YFCC metadata:** camera models and timestamp patterns to calibrate photo names and EXIF-like facts, if photo metadata looks too uniform.
- **The Stack v2 layouts:** real code-project file paths for code trees, if generated repos look too regular (gated: accept the terms on the Hub).
- **Compact task sets:** trees are stored as indented JSON (~47 MB per 1,000 tasks); compress or dedupe if sets grow large.
