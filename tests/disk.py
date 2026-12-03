"""Writing a spec on the host and scanning it back, with the code the sandbox runs in its
container (fs/diskops.py), so disk behavior is tested without Docker."""

import os
from pathlib import Path

from filesense_rl.fs.diskops import apply, scan
from filesense_rl.fs.materialize import spec_ops
from filesense_rl.fs.snapshot import state_from_scan
from filesense_rl.schema import TreeSpec, TreeState


def materialize(spec: TreeSpec, root: Path) -> Path:
    apply(os.fspath(root), *spec_ops(spec))
    return root


def snapshot(root: Path) -> TreeState:
    return state_from_scan(*scan(os.fspath(root)))
