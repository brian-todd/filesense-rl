"""Phase 1 acceptance: a 10,000-file, ~500 GB-logical tree fits in under 50 MB of real disk."""

import posixpath
import random
import time
from datetime import timedelta
from pathlib import Path

from filesense_rl.fs import disk_usage, materialize, snapshot, state_from_spec
from filesense_rl.schema import FileSpec, TreeSpec, spec_hash

from .factories import AWKWARD_NAMES, T0, file, tree

N_FILES = 10_000
N_SYMLINKS = 200
LOGICAL_BYTES = 500 * 10**9
MAX_REAL_BYTES = 50 * 10**6

TOP = ["Documents", "Downloads", "Pictures", "Videos", "Music", "Projects", ".config", "-old stuff"]
EXTS = [".pdf", ".jpg", ".mp4", ".flac", ".py", ".zip", ".log", ".txt", ".iso", ""]


def build_big_spec(seed: int = 1234) -> TreeSpec:
    """A deterministic home-directory-like spec: 8 top-level dirs x 6 years x 12 months."""
    rng = random.Random(seed)
    dirs: list[str] = []
    for top in TOP:
        dirs.append(top)
        for year in range(2021, 2027):
            dirs.append(f"{top}/{year}")
            dirs.extend(f"{top}/{year}/{month:02d} {top.lower()}" for month in range(1, 13))
    leaves = [d for d in dirs if d.count("/") == 2]

    # Heavy-tailed sizes (a few huge videos/ISOs, many small files), scaled to exactly 500 GB.
    n_regular = N_FILES - N_SYMLINKS
    raw = [rng.lognormvariate(0, 2.5) for _ in range(n_regular)]
    scale = LOGICAL_BYTES / sum(raw)
    sizes = [int(r * scale) for r in raw]
    sizes[0] += LOGICAL_BYTES - sum(sizes)

    files: list[FileSpec] = []
    for i, size in enumerate(sizes):
        parent = rng.choice(leaves)
        stem = AWKWARD_NAMES[i % len(AWKWARD_NAMES)] if i % 50 == 0 else f"file_{i:05d}"
        name = f"{stem[:200]} {i}{rng.choice(EXTS)}" if i % 50 == 0 else f"{stem}{rng.choice(EXTS)}"
        files.append(
            file(
                f"{parent}/{name}",
                size,
                mtime=T0 - timedelta(seconds=rng.randrange(5 * 365 * 86400), microseconds=i),
                mode=rng.choice([0o644, 0o600, 0o755, 0o444]),
            )
        )
    for j in range(N_SYMLINKS):
        top = TOP[j % len(TOP)]
        dest = rng.choice(files).path
        files.append(file(f"{top}/link {j}", symlink_to=posixpath.relpath(dest, top)))
    return tree(files, dirs=dirs, seed=seed)


def test_big_spec_is_deterministic() -> None:
    assert spec_hash(build_big_spec()) == spec_hash(build_big_spec())
    assert spec_hash(build_big_spec(1)) != spec_hash(build_big_spec(2))


def test_big_tree_is_sparse_and_round_trips(tmp_path: Path) -> None:
    spec = build_big_spec()
    assert len(spec.files) == N_FILES
    assert sum(f.size for f in spec.files) == LOGICAL_BYTES

    t0 = time.perf_counter()
    root = materialize(spec, tmp_path / "big")
    t1 = time.perf_counter()
    state = snapshot(root)
    t2 = time.perf_counter()
    real = disk_usage(root)

    print(
        f"\nbig tree: {len(spec.files)} files, {len(spec.dirs)} dirs, "
        f"{LOGICAL_BYTES / 1e9:.0f} GB logical, {real / 1e6:.2f} MB real; "
        f"materialize {t1 - t0:.2f}s, snapshot {t2 - t1:.2f}s"
    )
    assert state == state_from_spec(spec)
    assert real < MAX_REAL_BYTES
    links = [f for f in spec.files if f.is_symlink]
    assert all((root / f.path).exists() for f in links)  # every link resolves
