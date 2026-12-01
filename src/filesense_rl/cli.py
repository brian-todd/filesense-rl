"""`filesense` command-line entry point."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from filesense_rl import __version__

# Subcommands not built yet, mapped to the PLAN.md phase that delivers them.
_PENDING: dict[str, tuple[str, int]] = {}
_ORDER = ["gen", "materialize", "sandbox", "tasks", "content", "sft", "eval"]


def _count(text: str) -> int:
    """argparse type for a count that may be zero but not negative."""
    n = int(text)
    if n < 0:
        raise argparse.ArgumentTypeError(f"must be 0 or more, got {n}")
    return n


def _cmd_materialize(args: argparse.Namespace) -> int:
    from filesense_rl.fs import disk_usage, materialize, snapshot, state_from_spec
    from filesense_rl.schema import load_spec, spec_hash

    spec = load_spec(args.spec)
    try:
        root = materialize(spec, args.out)
    except (FileExistsError, NotADirectoryError) as e:
        print(f"filesense materialize: {e}", file=sys.stderr)
        return 1
    if args.verify and snapshot(root) != state_from_spec(spec):
        print(f"filesense materialize: {root} does not match the spec", file=sys.stderr)
        return 1
    logical = sum(f.size for f in spec.files)
    print(
        f"materialized {len(spec.files)} files, {len(spec.dirs)} dirs into {root}\n"
        f"spec {spec_hash(spec)[:16]}  logical {logical:,} B  real {disk_usage(root):,} B"
    )
    return 0


def _cmd_gen(args: argparse.Namespace) -> int:
    import json

    from filesense_rl.emit.life import GENERATOR_VERSION, PRESETS, life_tree
    from filesense_rl.schema import save_spec, spec_hash
    from filesense_rl.stats.shape import BAND_TOLERANCE, failures, report, shape

    out: Path | None = args.out
    if out is not None and out.exists() and any(out.iterdir()):
        print(f"filesense gen: output directory is not empty: {out}", file=sys.stderr)
        return 1
    cfg = PRESETS[args.size]
    trees = [life_tree(args.seed + i, cfg) for i in range(args.n)]
    if out is not None:
        (out / "trees").mkdir(parents=True, exist_ok=True)
        index = []
        for t in trees:
            h = spec_hash(t)
            save_spec(t, out / "trees" / f"{h}.json")
            index.append({"seed": t.seed, "hash": h})
        manifest = {
            "generator_version": GENERATOR_VERSION,
            "size": args.size,
            "config": cfg.model_dump(mode="json"),
            "trees": index,
        }
        text = json.dumps(manifest, sort_keys=True, indent=1, ensure_ascii=False)
        (out / "manifest.json").write_text(text + "\n", encoding="utf-8")
    files = sum(len(t.files) for t in trees)
    where = f" into {out}" if out is not None else ""
    print(f"generated {len(trees)} {args.size} trees ({files:,} files){where}")
    if not args.report:
        return 0
    shapes = [shape(t) for t in trees]
    print(report(shapes, cfg.tree))
    tol = f"at most {BAND_TOLERANCE:.0%} of trees may fall outside each band"
    failed = failures(shapes, cfg.tree)
    for why in failed:
        print(f"filesense gen: {why}", file=sys.stderr)
    print(f"shape check: {'FAIL' if failed else 'pass'} ({tol})")
    return 1 if failed else 0


def _cmd_sandbox(args: argparse.Namespace) -> int:
    from filesense_rl.env.docker import gc_containers
    from filesense_rl.env.image import build_image, docker_problem

    problem = docker_problem()
    if problem is not None:
        print(f"filesense sandbox: Docker is not usable: {problem}", file=sys.stderr)
        return 1
    if args.action == "build":
        print(build_image(quiet=not args.verbose))
    else:
        removed = gc_containers()
        print(f"removed {len(removed)} sandbox container(s)")
    return 0


def _cmd_tasks_gen(args: argparse.Namespace) -> int:
    from filesense_rl.tasks.build import EPISODES, FAMILIES, METADATA, generate
    from filesense_rl.tasks.splits import SPLITS
    from filesense_rl.tasks.store import DEFAULT_ROOT, save_task_set

    default = METADATA if args.trees == "template" else sorted(FAMILIES)
    families = args.families.split(",") if args.families else list(default)
    unknown = [f for f in families if f not in FAMILIES]
    if unknown:
        print(f"filesense tasks gen: unknown families {unknown}", file=sys.stderr)
        return 1
    needs_life = [f for f in families if f in EPISODES]
    if needs_life and args.trees == "template":
        print(
            f"filesense tasks gen: families {needs_life} need --trees life-small",
            file=sys.stderr,
        )
        return 1
    suffix = "" if args.trees == "template" else f"-{args.trees}"
    suffix += "" if args.split == "all" else f"-{args.split}"
    name = f"seed{args.seed}-n{args.n}-{''.join(families)}{suffix}"
    out = args.out or DEFAULT_ROOT / name
    styles = SPLITS[args.split]
    meta = {
        "seed": args.seed,
        "n": args.n,
        "families": families,
        "trees": args.trees,
        "split": args.split,
        "naming_styles": list(styles),
    }
    try:
        tasks = generate(args.seed, args.n, families, args.trees, styles)
        count = save_task_set(tasks, out, meta)
    except FileExistsError as e:
        print(f"filesense tasks gen: {e}", file=sys.stderr)
        return 1
    print(f"wrote {count} tasks to {out}")
    return 0


def _cmd_tasks_check(args: argparse.Namespace) -> int:
    from collections import defaultdict

    from filesense_rl.env.image import docker_available
    from filesense_rl.solvers.baselines import applies, needs_sandbox, score_records
    from filesense_rl.tasks.store import load_task_set

    records = load_task_set(args.dir)
    if args.solver == "reference":
        records = [r for r in records if r.reference is not None]
    records = [r for r in records if applies(args.solver, r.task.family)]
    records = records[: args.limit] if args.limit is not None else records
    if any(needs_sandbox(args.solver, r) for r in records) and not docker_available():
        print("filesense tasks check: Docker is not available", file=sys.stderr)
        return 1
    scores = score_records(records, args.solver, workers=args.workers)
    by_family: dict[str, list[float]] = defaultdict(list)
    clear: dict[str, list[float]] = defaultdict(list)  # leaving out ambiguous keys
    fails: dict[str, int] = defaultdict(int)
    for r, s in zip(records, scores, strict=True):
        assert s is not None
        by_family[r.task.family].append(s.reward)
        if not r.key.ambiguous:
            clear[r.task.family].append(s.reward)
        fails[r.task.family] += s.hard_fail is not None
    print(f"solver {args.solver}: {len(records)} tasks")
    print(
        f"{'family':<8}{'tasks':>7}{'mean':>9}{'min':>9}{'max':>9}{'hard fails':>12}"
        f"{'ambiguous':>11}{'clear mean':>12}"
    )
    for fam in sorted(by_family):
        xs, ys = by_family[fam], clear[fam]
        mean = sum(xs) / len(xs)
        clear_mean = f"{sum(ys) / len(ys):>12.3f}" if ys else f"{'-':>12}"
        print(
            f"{fam:<8}{len(xs):>7}{mean:>9.3f}{min(xs):>9.3f}{max(xs):>9.3f}{fails[fam]:>12}"
            f"{len(xs) - len(ys):>11}{clear_mean}"
        )
    return 0


def _cmd_content_fetch(args: argparse.Namespace) -> int:
    from filesense_rl.content.adapters import open_images

    files = (
        open_images.FILES
        if args.files is None
        else tuple(f"data/train_0-{i:05d}-of-00100.parquet" for i in range(args.files))
    )
    print(f"fetching {len(files)} Open Images files (~494 MB each) into {args.root}")
    kept = open_images.fetch(args.root, files)
    print(f"kept {sum(kept.values())} photos: " + ", ".join(f"{k} {n}" for k, n in kept.items()))
    return 0


def _cmd_sft_build(args: argparse.Namespace) -> int:
    from filesense_rl.content.resolve import Content
    from filesense_rl.content.thumbnail import ThumbStore
    from filesense_rl.env.image import docker_available, ensure_image
    from filesense_rl.provenance import code_version
    from filesense_rl.render.sft import DEFAULT_ROOT, MIN_TASK_SCORE, build, save
    from filesense_rl.tasks.build import derive_seed, generate
    from filesense_rl.tasks.splits import SPLITS

    if not docker_available():
        print("filesense sft build: Docker is not available", file=sys.stderr)
        return 1
    name = f"seed{args.seed}-life{args.life}-template{args.template}"
    name += "" if args.split == "train" else f"-{args.split}"
    styles = SPLITS[args.split]
    out = args.out or DEFAULT_ROOT / name
    if out.exists() and any(out.iterdir()):
        print(f"filesense sft build: output directory is not empty: {out}", file=sys.stderr)
        return 1
    template_seed = derive_seed(args.seed, "template")
    records = [
        *generate(args.seed, args.life, trees="life-small", styles=styles),
        *generate(template_seed, args.template, trees="template", styles=styles),
    ]
    thumbs = ThumbStore(args.content_root)
    examples, report = build(
        records,
        resolver=Content(args.content_root),
        thumbs=thumbs,
        image_share=args.image_share,
        slip_share=args.slip_share,
        workers=args.workers,
        image=ensure_image(),
    )
    meta = {
        "seed": args.seed,
        "life_tasks": args.life,
        "template_tasks": args.template,
        "template_seed": template_seed,
        "split": args.split,
        "naming_styles": list(styles),
        "image_share": args.image_share,
        "slip_share": args.slip_share,
        "min_task_score": MIN_TASK_SCORE,
        "thumbs": str(thumbs.root),
        "code": code_version(),  # what built it (a check flags data older than the code)
        **report.as_dict(),
    }
    save(examples, out, meta)
    print(f"wrote {len(examples)} examples ({len(records)} tasks) to {out}")
    for fam in sorted(report.tasks):
        drops = ", ".join(
            f"{why} {n}" for (f, why), n in sorted(report.dropped.items()) if f == fam
        )
        print(
            f"  {fam}: {report.kept[fam]}/{report.tasks[fam]} kept"
            + (f" ({drops})" if drops else "")
        )
    return 0


def _cmd_eval(args: argparse.Namespace) -> int:
    # The harness lives in eval/ beside the package (it needs the optional train group).
    root = Path(__file__).resolve().parents[2]
    if not (root / "eval" / "report.py").exists():
        print("filesense eval: run it from a source checkout (eval/report.py)", file=sys.stderr)
        return 1
    sys.path.insert(0, str(root))
    try:
        from eval.report import main as report_main
    except ImportError as e:
        print(f"filesense eval: {e}; install the train group: uv sync --group train",
              file=sys.stderr)  # fmt: skip
        return 1
    return report_main(args.rest)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="filesense",
        description="Synthetic personal filesystems with hidden ground truth.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)

    for name in _ORDER:
        if name == "gen":
            help_text = "Generate life-simulator trees (TreeSpecs) from consecutive seeds."
            p = sub.add_parser(name, help=help_text, description=help_text)
            p.add_argument("--seed", type=int, default=0, help="first seed (default 0)")
            p.add_argument("--n", type=_count, default=1, help="number of trees (default 1)")
            p.add_argument("--size", choices=["small", "full"], default="full")
            p.add_argument("--out", type=Path, help="write trees/<hash>.json and a manifest here")
            p.add_argument(
                "--report",
                action="store_true",
                help="print shape metrics; exit 1 if the set is out of range",
            )
            p.set_defaults(func=_cmd_gen)
        elif name == "materialize":
            help_text = "Write a TreeSpec to disk as sparse files."
            p = sub.add_parser(name, help=help_text, description=help_text)
            p.add_argument("spec", type=Path, help="TreeSpec JSON file")
            p.add_argument("out", type=Path, help="output root (must be missing or empty)")
            p.add_argument(
                "--no-verify",
                dest="verify",
                action="store_false",
                help="skip snapshotting the result and comparing it to the spec",
            )
            p.set_defaults(func=_cmd_materialize)
        elif name == "tasks":
            help_text = "Generate task sets, or score a solver on one in the sandbox."
            p = sub.add_parser(name, help=help_text, description=help_text)
            tsub = p.add_subparsers(dest="action", metavar="ACTION", required=True)
            g = tsub.add_parser("gen", help="generate a task set (a fresh tree per task)")
            g.add_argument("--n", type=int, default=1000, help="number of tasks (default 1000)")
            g.add_argument("--seed", type=int, default=0)
            g.add_argument(
                "--families",
                help="comma-separated letters (default: A-F on template trees, A-M on life trees)",
            )
            g.add_argument(
                "--trees",
                choices=["template", "life-small"],
                default="template",
                help="tree generator (default template)",
            )
            g.add_argument(
                "--split",
                choices=["all", "train", "held-out"],
                default="all",
                help="naming styles: train (no kebab), held-out (kebab only), or all (default)",
            )
            g.add_argument(
                "--out",
                type=Path,
                help="output dir (default /data/projects/filesense-rl/tasks/<name>)",
            )
            g.set_defaults(func=_cmd_tasks_gen)
            c = tsub.add_parser("check", help="run a solver on a task set and report rewards")
            c.add_argument("dir", type=Path, help="task set directory")
            from filesense_rl.solvers.baselines import CONTENT_SOLVERS, PLANS, SOLVERS

            solvers = sorted(SOLVERS | CONTENT_SOLVERS | PLANS)
            c.add_argument("--solver", choices=solvers, default="oracle")
            c.add_argument("--workers", type=int, default=8, help="parallel sandboxes")
            c.add_argument("--limit", type=_count, help="only the first N tasks")
            c.set_defaults(func=_cmd_tasks_check)
        elif name == "content":
            from filesense_rl.content.thumbnail import DEFAULT_CACHE

            help_text = "Fetch real content sources into the content cache."
            p = sub.add_parser(name, help=help_text, description=help_text)
            csub = p.add_subparsers(dest="action", metavar="ACTION", required=True)
            f = csub.add_parser("fetch", help="download a source and index it")
            f.add_argument("source", choices=["photos"], help="photos: Open Images")
            f.add_argument(
                "--files",
                type=_count,
                help="how many parquet files to read (default 10, ~494 MB each)",
            )
            f.add_argument(
                "--root",
                type=Path,
                default=DEFAULT_CACHE,
                help=f"content cache (default {DEFAULT_CACHE})",
            )
            f.set_defaults(func=_cmd_content_fetch)
        elif name == "sft":
            from filesense_rl.content.thumbnail import DEFAULT_CACHE
            from filesense_rl.render.sft import IMAGE_SHARE, SLIP_SHARE

            help_text = "Build SFT datasets: oracle trajectories that pass the verifiers."
            p = sub.add_parser(name, help=help_text, description=help_text)
            ssub = p.add_subparsers(dest="action", metavar="ACTION", required=True)
            b = ssub.add_parser(
                "build", help="generate tasks, run the solvers in the sandbox, write JSONL"
            )
            b.add_argument("--seed", type=int, default=0)
            b.add_argument(
                "--life", type=_count, default=9100, help="tasks on life trees, A-M (default 9100)"
            )
            b.add_argument(
                "--template",
                type=_count,
                default=1800,
                help="tasks on template trees, A-F (default 1800)",
            )
            b.add_argument(
                "--image-share",
                type=float,
                default=IMAGE_SHARE,
                help=f"share of content episodes that peek thumbnails (default {IMAGE_SHARE})",
            )
            b.add_argument(
                "--slip-share",
                type=float,
                default=SLIP_SHARE,
                help="share of tool episodes that show a mistaken peek, then its fix "
                f"(default {SLIP_SHARE})",
            )
            b.add_argument(
                "--content-root",
                type=Path,
                default=DEFAULT_CACHE,
                help=f"content cache (default {DEFAULT_CACHE})",
            )
            b.add_argument(
                "--split",
                choices=["train", "held-out", "all"],
                default="train",
                help="naming styles of the trees (default train: the held-out style left out)",
            )
            b.add_argument("--workers", type=int, default=8, help="parallel sandboxes")
            b.add_argument(
                "--out",
                type=Path,
                help="output dir (default /data/projects/filesense-rl/sft/<name>)",
            )
            b.set_defaults(func=_cmd_sft_build)
        elif name == "sandbox":
            help_text = "Build the sandbox image or remove leftover sandbox containers."
            p = sub.add_parser(name, help=help_text, description=help_text)
            p.add_argument("action", choices=["build", "gc"])
            p.add_argument("-v", "--verbose", action="store_true", help="show docker output")
            p.set_defaults(func=_cmd_sandbox)
        elif name == "eval":
            help_text = "Run a model on eval task sets and report (eval/report.py; needs a GPU)."
            p = sub.add_parser(name, help=help_text, description=help_text, add_help=False)
            p.add_argument("rest", nargs=argparse.REMAINDER, help="eval/report.py arguments")
            p.set_defaults(func=_cmd_eval)
        else:
            help_text = _PENDING[name][0]
            sub.add_parser(name, help=help_text, description=help_text)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["eval"]:  # every argument (--help too) belongs to eval/report.py
        return _cmd_eval(argparse.Namespace(rest=argv[1:]))
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command in _PENDING:
        phase = _PENDING[args.command][1]
        msg = f"filesense {args.command}: not implemented yet (PLAN.md phase {phase})"
        print(msg, file=sys.stderr)
        return 2

    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
