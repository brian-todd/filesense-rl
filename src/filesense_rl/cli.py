"""`filesense` command-line entry point."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from filesense_rl import __version__

# Subcommands not built yet, mapped to the PLAN.md phase that delivers them.
_PENDING: dict[str, tuple[str, int]] = {
    "gen": ("Generate a TreeSpec from a config and seed.", 4),
    "tasks": ("Emit tasks and answer keys for a TreeSpec.", 3),
    "sft": ("Render SFT trajectories.", 8),
    "eval": ("Run the eval harness.", 9),
}
_ORDER = ["gen", "materialize", "sandbox", "tasks", "sft", "eval"]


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


def _cmd_sandbox(args: argparse.Namespace) -> int:
    from filesense_rl.env.docker import gc_containers
    from filesense_rl.env.image import build_image, docker_available

    if not docker_available():
        print("filesense sandbox: Docker is not available", file=sys.stderr)
        return 1
    if args.action == "build":
        print(build_image(quiet=not args.verbose))
    else:
        removed = gc_containers()
        print(f"removed {len(removed)} sandbox container(s)")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="filesense",
        description="Synthetic personal filesystems with hidden ground truth.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)

    for name in _ORDER:
        if name == "materialize":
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
        elif name == "sandbox":
            help_text = "Build the sandbox image or remove leftover sandbox containers."
            p = sub.add_parser(name, help=help_text, description=help_text)
            p.add_argument("action", choices=["build", "gc"])
            p.add_argument("-v", "--verbose", action="store_true", help="show docker output")
            p.set_defaults(func=_cmd_sandbox)
        else:
            help_text = _PENDING[name][0]
            sub.add_parser(name, help=help_text, description=help_text)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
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
