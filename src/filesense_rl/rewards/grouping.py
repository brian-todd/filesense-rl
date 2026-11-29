"""Family M: how well a reorganized tree keeps related files together.

**Clusters.** A grouped file's cluster is its folder, raised to the highest ancestor
(below the home folder) whose subtree holds files of one group at most. So
`Trips/Lima/Photos` and `Trips/Lima/Docs` are one cluster when `Trips/Lima` holds only
the Lima trip, while `Trips/` with two trips under it is not. A file in no group climbs
the same way only if its own folder holds grouped files: a loose note in `Trips/Lima/`
is together with the trip, but loose files in `Docs/Misc/` are not together with the
trip in `Docs/Lima/`. Only scored files (movable ones) count toward purity.

**Pair F1.** Over every pair of scored files where at least one belongs to a group, a
pair should share a cluster exactly when the two files share a group. Two files in no
group say nothing about each other, so their pairs are left out. Folder names play no
part, so naming can't game it. Counted per (cluster, group) cell, not per pair, so it is
linear in the number of files.

**Must move.** On the original tree, a group's files outside its largest cluster have
to move; churn charges only for moves beyond that count.
"""

from __future__ import annotations

import posixpath
from collections import Counter, defaultdict
from collections.abc import Mapping

from filesense_rl.schema.paths import ancestors


def clusters(labels: Mapping[str, str | None]) -> dict[str, str]:
    """Each path's cluster dir ("" = the home folder), given path -> group (None = none)."""
    groups_under: dict[str, set[str]] = defaultdict(set)
    for path, g in labels.items():
        if g is not None:
            for a in ancestors(path):
                groups_under[a].add(g)
    out: dict[str, str] = {}
    for path, g in labels.items():
        c = posixpath.dirname(path)
        climbs = g is not None or bool(groups_under.get(c))
        while c and climbs:
            parent = posixpath.dirname(c)
            if not parent or len(groups_under[parent]) > 1:
                break
            c = parent
        out[path] = c
    return out


def _pairs(n: int) -> int:
    return n * (n - 1) // 2


def pair_f1(labels: Mapping[str, str | None], cluster_of: Mapping[str, str]) -> float:
    """Pairwise F1 of the clusters against the groups (1.0 when no pair counts)."""
    cell: Counter[tuple[str, str | None]] = Counter()
    for path, g in labels.items():
        cell[(cluster_of[path], g)] += 1
    per_cluster: Counter[str] = Counter()
    ungrouped: Counter[str] = Counter()
    per_group: Counter[str] = Counter()
    tp = 0
    for (c, g), n in cell.items():
        per_cluster[c] += n
        if g is None:
            ungrouped[c] += n
        else:
            per_group[g] += n
            tp += _pairs(n)
    together = sum(_pairs(n) - _pairs(ungrouped[c]) for c, n in per_cluster.items())
    related = sum(_pairs(n) for n in per_group.values())
    fp, fn = together - tp, related - tp
    if tp + fp + fn == 0:
        return 1.0
    return 2 * tp / (2 * tp + fp + fn)


def must_move(labels: Mapping[str, str | None]) -> int:
    """How many files have to move so each group shares one cluster (in this tree)."""
    cluster_of = clusters(labels)
    per_group: dict[str, Counter[str]] = defaultdict(Counter)
    for path, g in labels.items():
        if g is not None:
            per_group[g][cluster_of[path]] += 1
    return sum(c.total() - max(c.values()) for c in per_group.values())


def stem(path: str) -> str:
    """A file's name without its last extension ("RAW/DSC_0042.NEF" -> "DSC_0042")."""
    name = posixpath.basename(path)
    return name.rsplit(".", 1)[0] if "." in name[1:] else name
