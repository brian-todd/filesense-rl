"""Shape metrics on a hand-built tree, and the range check."""

import dataclasses

import pytest

from filesense_rl.schema import TreeConfig
from filesense_rl.stats.shape import BANDS, Shape, failures, problems, report, shape

from .factories import file, tree


def test_shape_of_a_small_tree() -> None:
    spec = tree(
        [
            file("a.txt", 10),
            file("d/b.txt", 1_000),
            file("d/c.txt", 100_000),
            file("d/e/f.txt", 10_000_000),
            file("d/link", symlink_to="b.txt"),
        ],
        dirs=["d", "d/e"],
    )
    s = shape(spec)
    assert (s.files, s.dirs, s.max_depth) == (5, 2, 3)
    assert s.mean_depth == pytest.approx((1 + 2 + 2 + 3 + 2) / 5)
    assert s.median_files_per_dir == 1  # "" -> 1, "d" -> 3, "d/e" -> 1
    assert s.p90_files_per_dir == 3
    assert s.median_size == pytest.approx((1_000 + 100_000) / 2)  # symlink excluded
    assert s.size_decades == pytest.approx(6.0)  # 10_000_000 / 10
    assert s.dirs_per_file == pytest.approx(2 / 5)
    assert s.distinct_names == 1.0


def test_problems_name_each_metric_out_of_range() -> None:
    good = {m: (lo + hi) / 2 for m, (lo, hi) in BANDS.items()}
    s = Shape(files=100, dirs=10, max_depth=4, **good)
    cfg = TreeConfig(target_files=(30, 150), max_depth=6)
    assert problems(s, cfg) == []
    bad = dataclasses.replace(s, files=200, max_depth=7, distinct_names=0.2)
    assert problems(bad, cfg) == [
        "files 200 outside 30..150",
        "max_depth 7 > 6",
        "distinct_names 0.2 outside 0.6..1",
    ]
    table = report([s, bad], cfg)
    assert "distinct_names" in table.splitlines()[-1]
    assert table.splitlines()[-1].split()[-1] == "1"


def test_bands_allow_a_few_outliers_but_hard_limits_none() -> None:
    mid = {m: (lo + hi) / 2 for m, (lo, hi) in BANDS.items()}
    good = Shape(files=100, dirs=10, max_depth=4, **mid)
    odd = dataclasses.replace(good, distinct_names=0.2)
    cfg = TreeConfig(target_files=(30, 150), max_depth=6)
    assert failures([good] * 19 + [odd], cfg) == []  # 5% outside one band: fine
    assert failures([good] * 9 + [odd], cfg) == ["distinct_names: 1 of 10 trees outside 0.6..1"]
    deep = dataclasses.replace(good, max_depth=7)
    assert failures([good] * 99 + [deep], cfg) == ["max_depth: 1 of 100 trees outside 1..6"]
