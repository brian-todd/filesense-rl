"""Tree shape: a few metrics per tree, and loose bands they should fall inside.

The bands are priors, not a fit. They follow the qualitative findings of file-system
metadata studies: file sizes are heavy-tailed (spanning several orders of magnitude);
most directories hold few files, with a long tail of large ones; and files sit in a
handful of levels, not deep chains.

    Agrawal, Bolosky, Douceur, Lorch. "A Five-Year Study of File-System Metadata."
    FAST '07.
    Agrawal, Arpaci-Dusseau, Arpaci-Dusseau. "Generating Realistic Impressions for
    File-System Benchmarking." FAST '09.

Those studies measured whole Windows desktop disks from the early 2000s, not home
folders, so the numbers here are our own and loose on purpose, set before looking at
generator output. They describe typical trees: a set passes if at most BAND_TOLERANCE of
its trees fall outside any one band (a messy student's 700-photo camera roll is real,
just not typical). The file-count range and max depth are hard limits from the config
and hold for every tree. A set that fails should change the generator, not the band.

`distinct_names` (unique basenames / files) is the trigger for growing the NameBank with
a small model: if names start repeating, the word lists are too small.
"""

from __future__ import annotations

import math
import statistics
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass

from filesense_rl.schema import TreeSpec
from filesense_rl.schema.config import TreeConfig

KB = 1024
MB = 1024 * KB

# metric -> (low, high), inclusive.
BANDS: dict[str, tuple[float, float]] = {
    "mean_depth": (1.5, 6.0),  # path components per file, name included
    "median_files_per_dir": (1.0, 40.0),  # direct files, over dirs that hold any
    "p90_files_per_dir": (2.0, 300.0),
    "median_size": (4 * KB, 16 * MB),  # bytes, over regular files
    "size_decades": (1.5, 6.0),  # log10(p90 / p10) of regular-file sizes
    "dirs_per_file": (0.02, 0.6),
    "distinct_names": (0.6, 1.0),
}
BAND_TOLERANCE = 0.05  # share of trees allowed outside any one band


@dataclass(frozen=True)
class Shape:
    files: int
    dirs: int
    max_depth: int
    mean_depth: float
    median_files_per_dir: float
    p90_files_per_dir: float
    median_size: float
    size_decades: float
    dirs_per_file: float
    distinct_names: float

    def as_dict(self) -> dict[str, float]:
        return asdict(self)


def _quantile(xs: Sequence[float], q: float) -> float:
    ordered = sorted(xs)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def shape(spec: TreeSpec) -> Shape:
    files = spec.files
    depths = [f.path.count("/") + 1 for f in files]
    per_dir = Counter(f.path.rpartition("/")[0] for f in files)
    sizes = [max(1, f.size) for f in files if not f.is_symlink]
    names = Counter(f.path.rpartition("/")[2] for f in files)
    return Shape(
        files=len(files),
        dirs=len(spec.dirs),
        max_depth=max(depths),
        mean_depth=statistics.fmean(depths),
        median_files_per_dir=statistics.median(per_dir.values()),
        p90_files_per_dir=_quantile(list(per_dir.values()), 0.9),
        median_size=statistics.median(sizes),
        size_decades=math.log10(_quantile(sizes, 0.9) / _quantile(sizes, 0.1)),
        dirs_per_file=len(spec.dirs) / len(files),
        distinct_names=len(names) / len(files),
    )


def problems(s: Shape, cfg: TreeConfig) -> list[str]:
    """Every way a tree's shape is out of range (empty if none). Hard limits (file count,
    max depth) must hold for every tree; bands only for most (see `failures`)."""
    out = []
    lo, hi = cfg.target_files
    if not lo <= s.files <= hi:
        out.append(f"files {s.files} outside {lo}..{hi}")
    if s.max_depth > cfg.max_depth:
        out.append(f"max_depth {s.max_depth} > {cfg.max_depth}")
    values = s.as_dict()
    for metric, (low, high) in BANDS.items():
        if not low <= values[metric] <= high:
            out.append(f"{metric} {values[metric]:.3g} outside {low:g}..{high:g}")
    return out


def _bands(cfg: TreeConfig) -> dict[str, tuple[float, float]]:
    lo, hi = cfg.target_files
    return {"files": (lo, hi), "max_depth": (1, cfg.max_depth), **BANDS}


def failures(shapes: Sequence[Shape], cfg: TreeConfig) -> list[str]:
    """Why a set of trees fails (empty if it passes): any tree breaking a hard limit, or
    more than BAND_TOLERANCE of trees outside a band."""
    out = []
    for metric, (low, high) in _bands(cfg).items():
        n = sum(not low <= s.as_dict()[metric] <= high for s in shapes)
        limit = 0 if metric in ("files", "max_depth") else BAND_TOLERANCE * len(shapes)
        if n > limit:
            out.append(f"{metric}: {n} of {len(shapes)} trees outside {low:g}..{high:g}")
    return out


def report(shapes: Sequence[Shape], cfg: TreeConfig) -> str:
    """A table: each metric's min / median / max over the trees, its band, and how many
    trees fall outside it."""
    rows = [f"{'metric':<22}{'min':>12}{'median':>12}{'max':>12}{'band':>22}{'out':>6}"]
    for metric, (low, high) in _bands(cfg).items():
        xs = [s.as_dict()[metric] for s in shapes]
        out = sum(not low <= x <= high for x in xs)
        band = f"{low:g}..{high:g}"
        rows.append(
            f"{metric:<22}{min(xs):>12.4g}{statistics.median(xs):>12.4g}{max(xs):>12.4g}"
            f"{band:>22}{out:>6}"
        )
    return "\n".join(rows)
