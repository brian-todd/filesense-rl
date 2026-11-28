"""In-container helper for the FileSense sandbox. Standard library only.

Runs as the sandbox user *without* the LD_PRELOAD shim, so it sees raw disk values.

    helper.py apply            stdin: {"root", "offset_s", "now_ns", "dirs", "files"}
                               -> {"mat_end_ns", "tree_dev"}
    helper.py scan ROOT        -> {"dirs": [...], "files": [...]}  (raw disk-frame times)
    helper.py rm ROOT ARGS...  GNU-style rm that moves operands into ROOT/.Trash
    helper.py ident ROOT PATH  -> {"kind": ..., "id": ...}  (follows symlinks, like cat)
"""

from __future__ import annotations

import json
import os
import stat
import sys
import time

try:
    import diskops  # ty: ignore[import-not-found]  # in the image: copied next to this file
except ImportError:  # on the host (tests)
    from filesense_rl.fs import diskops

TRASH = ".Trash"


def cmd_apply() -> int:
    req = json.load(sys.stdin)
    diskops.apply(
        req["root"],
        [tuple(d) for d in req["dirs"]],
        [tuple(f) for f in req["files"]],
        offset_ns=req["offset_s"] * 1_000_000_000,
        tag=True,
    )
    # The root's mtime would otherwise be "whenever the tree was written".
    root_t = req["now_ns"] + req["offset_s"] * 1_000_000_000
    os.utime(req["root"], ns=(root_t, root_t))
    mat_end = time.time_ns()
    # Kernel ctimes use a coarse clock; make sure anything changed later is strictly newer.
    time.sleep(0.02)
    json.dump({"mat_end_ns": mat_end, "tree_dev": os.stat(req["root"]).st_dev}, sys.stdout)
    return 0


def cmd_scan(root: str) -> int:
    dirs, files = diskops.scan(root)
    json.dump({"dirs": dirs, "files": files}, sys.stdout)  # ensure_ascii keeps odd bytes
    return 0


# ---------------------------------------------------------------- rm ----------


def quote(name: str) -> str:
    """GNU 'shell-escape-always' quoting, as coreutils uses in diagnostics: printable runs
    in single quotes, control characters as $'\\n' segments."""
    escapes = {
        "\a": "\\a",
        "\b": "\\b",
        "\t": "\\t",
        "\n": "\\n",
        "\v": "\\v",
        "\f": "\\f",
        "\r": "\\r",
    }
    controls = any(ord(c) < 32 or ord(c) == 127 for c in name)
    if "'" in name and not controls and not any(c in name for c in '"$`\\!'):
        return f'"{name}"'  # GNU prefers "it's" over 'it'\''s' when that's safe
    out: list[str] = []
    run: list[str] = []

    def flush() -> None:
        if run:
            out.append("'" + "".join(run).replace("'", "'\\''") + "'")
            run.clear()

    ctl: list[str] = []  # consecutive control characters share one $'...' segment

    def flush_ctl() -> None:
        if ctl:
            out.append("$'" + "".join(ctl) + "'")
            ctl.clear()

    for c in name:
        if ord(c) < 32 or ord(c) == 127:
            flush()
            ctl.append(escapes.get(c, f"\\{ord(c):03o}"))
        else:
            flush_ctl()
            run.append(c)
    flush()
    flush_ctl()
    if not out or out[0].startswith("$"):
        out.insert(0, "''")
    return "".join(out)


def _usage_error(msg: str) -> int:
    sys.stderr.write(f"rm: {msg}\nTry 'rm --help' for more information.\n")
    return 1


def cmd_rm(root: str, argv: list[str]) -> int:
    force = recursive = empty_dirs = verbose = False
    operands: list[str] = []
    only_operands = False
    for arg in argv:
        if only_operands or arg == "-" or not arg.startswith("-"):
            operands.append(arg)
        elif arg == "--":
            only_operands = True
        elif arg.startswith("--"):
            name = arg[2:]
            if name == "force":
                force = True
            elif name == "recursive":
                recursive = True
            elif name == "dir":
                empty_dirs = True
            elif name == "verbose":
                verbose = True
            else:
                return _usage_error(f"unrecognized option '{arg}'")
        else:
            for ch in arg[1:]:
                if ch == "f":
                    force = True
                elif ch in "rR":
                    recursive = True
                elif ch == "d":
                    empty_dirs = True
                elif ch == "v":
                    verbose = True
                else:
                    return _usage_error(f"invalid option -- '{ch}'")
    if not operands:
        return 0 if force else _usage_error("missing operand")

    root = os.path.realpath(root)
    trash = os.path.join(root, TRASH)
    status = 0
    for op in operands:
        base = os.path.basename(op.rstrip("/")) or op
        if base in (".", ".."):
            sys.stderr.write(
                f"rm: refusing to remove '.' or '..' directory: skipping {quote(op)}\n"
            )
            status = 1
            continue
        parent = os.path.realpath(os.path.dirname(os.path.abspath(op)) or "/")
        target = os.path.join(parent, base)
        inside = parent == root or parent.startswith(root + os.sep)
        in_trash = target == trash or target.startswith(trash + os.sep)
        try:
            st = os.lstat(target)
        except FileNotFoundError:
            if not force:
                sys.stderr.write(f"rm: cannot remove {quote(op)}: No such file or directory\n")
                status = 1
            continue
        if not inside or in_trash:
            sys.stderr.write(f"rm: cannot remove {quote(op)}: Permission denied\n")
            status = 1
            continue
        is_dir = stat.S_ISDIR(st.st_mode)
        if is_dir and not recursive:
            if not empty_dirs:
                sys.stderr.write(f"rm: cannot remove {quote(op)}: Is a directory\n")
                status = 1
                continue
            if os.listdir(target):
                sys.stderr.write(f"rm: cannot remove {quote(op)}: Directory not empty\n")
                status = 1
                continue
        os.makedirs(trash, mode=0o700, exist_ok=True)
        dest, n = os.path.join(trash, base), 1
        while os.path.lexists(dest):
            n += 1
            dest = os.path.join(trash, f"{base} {n}")
        os.rename(target, dest)
        if verbose:
            kind = "removed directory" if is_dir else "removed"
            sys.stdout.write(f"{kind} {quote(op)}\n")
    return status


# ------------------------------------------------------------- ident ----------


def cmd_ident(root: str, path: str) -> int:
    root = os.path.realpath(root)
    try:
        real = os.path.realpath(path, strict=True)
        st = os.stat(real)
    except OSError:
        json.dump({"kind": "missing", "id": None}, sys.stdout)
        return 0
    inside = real == root or real.startswith(root + os.sep)
    if stat.S_ISDIR(st.st_mode):
        kind = "dir"
    elif stat.S_ISREG(st.st_mode):
        kind = "file"
    else:
        kind = "other"
    file_id = None
    if kind == "file" and inside:
        try:
            file_id = os.getxattr(real, diskops.XATTR_ID).decode()
        except OSError:
            file_id = None
    json.dump({"kind": kind, "id": file_id, "inside": inside}, sys.stdout)
    return 0


def main(argv: list[str]) -> int:
    cmd, rest = argv[0], argv[1:]
    if cmd == "apply":
        return cmd_apply()
    if cmd == "scan":
        return cmd_scan(rest[0])
    if cmd == "rm":
        return cmd_rm(rest[0], rest[1:])
    if cmd == "ident":
        return cmd_ident(rest[0], rest[1])
    sys.stderr.write(f"helper: unknown command {cmd!r}\n")
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
