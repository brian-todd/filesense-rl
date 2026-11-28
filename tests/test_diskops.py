import ast
import os
import sys
from pathlib import Path

from filesense_rl.fs import diskops


def test_diskops_imports_only_stdlib() -> None:
    # The sandbox helper runs this module on a bare Python with none of our dependencies.
    tree = ast.parse(Path(diskops.__file__).read_text())
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported <= sys.stdlib_module_names | {"__future__"}, imported


def test_tagging_and_offset(tmp_path: Path) -> None:
    root = os.fspath(tmp_path / "t")
    offset = 3_600 * 10**9
    diskops.apply(
        root,
        dirs=[("d", 5 * 10**18)],
        files=[("d/f", 10, 0o640, 1 * 10**18, 2 * 10**18, 3 * 10**18, None, "7")],
        offset_ns=offset,
        tag=True,
    )
    f = tmp_path / "t" / "d" / "f"
    assert os.getxattr(f, diskops.XATTR_CTIME) == str(3 * 10**18).encode()
    assert os.getxattr(f, diskops.XATTR_ID) == b"7"
    assert os.lstat(f).st_mtime_ns == 2 * 10**18 + offset
    dirs, files = diskops.scan(root)
    assert [(p, m) for p, m, _ in dirs] == [("d", 5 * 10**18 + offset)]
    assert [(p, s, m, mode, fid) for p, s, m, mode, _t, _i, fid in files] == [
        ("d/f", 10, 2 * 10**18 + offset, 0o640, "7")
    ]
