"""`filesense` command-line entry point."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

from filesense_rl import __version__

# Subcommands not built yet, mapped to the PLAN.md phase that delivers them.
_PENDING: dict[str, tuple[str, int]] = {
    "gen": ("Generate a TreeSpec from a config and seed.", 4),
    "materialize": ("Write a TreeSpec to disk as sparse files.", 1),
    "tasks": ("Emit tasks and answer keys for a TreeSpec.", 3),
    "sft": ("Render SFT trajectories.", 8),
    "eval": ("Run the eval harness.", 9),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="filesense",
        description="Synthetic personal filesystems with hidden ground truth.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)

    for name, (help_text, _phase) in _PENDING.items():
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

    parser.error(f"unknown command {args.command!r}")
    return 2  # unreachable; parser.error exits


if __name__ == "__main__":
    sys.exit(main())
