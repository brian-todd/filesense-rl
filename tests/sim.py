"""A tiny simulator of filesystem changes at the TreeState level, for verifier tests.

It mimics what the sandbox snapshot reports after a script: paths, sizes, mtimes, modes,
and identity xattrs (kept by mv and the sandbox's cp, absent on new files). Dir mtimes
aren't modeled; verifiers ignore them.
"""

from __future__ import annotations

import posixpath

from filesense_rl.fs import state_from_spec
from filesense_rl.rewards.verify import Outcome, initial_ids
from filesense_rl.schema import DirState, FileState, TreeSpec, TreeState
from filesense_rl.schema.paths import ancestors


class Sim:
    def __init__(self, spec: TreeSpec) -> None:
        st = state_from_spec(spec)
        self.files: dict[str, FileState] = {f.path: f for f in st.files}
        self.dirs: set[str] = {d.path for d in st.dirs}
        self.ids: dict[str, str] = initial_ids(spec)

    def _parents(self, path: str) -> None:
        self.dirs |= set(ancestors(path))

    def mkdir(self, path: str) -> Sim:
        self.dirs |= {path, *ancestors(path)}
        return self

    def rmdir(self, path: str) -> Sim:
        assert not any(p.startswith(path + "/") for p in [*self.files, *self.dirs])
        self.dirs.discard(path)
        return self

    def mv(self, src: str, dst: str) -> Sim:
        """Rename a file or a whole dir (dst is the full new path)."""
        if src in self.dirs:
            moved = [p for p in [*self.files, *self.dirs] if p == src or p.startswith(src + "/")]
            for p in moved:
                new = dst + p[len(src) :]
                if p in self.dirs:
                    self.dirs.discard(p)
                    self.dirs.add(new)
                else:
                    self._move_file(p, new)
            self._parents(dst)
            return self
        self._move_file(src, dst)
        self._parents(dst)
        return self

    def _move_file(self, src: str, dst: str) -> None:
        f = self.files.pop(src)
        self.files[dst] = f.model_copy(update={"path": dst})
        if src in self.ids:
            self.ids[dst] = self.ids.pop(src)

    def rm(self, path: str) -> Sim:
        if path in self.dirs:
            for p in [p for p in self.files if p.startswith(path + "/")]:
                self.rm(p)
            for p in [p for p in self.dirs if p == path or p.startswith(path + "/")]:
                self.dirs.discard(p)
            return self
        del self.files[path]
        self.ids.pop(path, None)
        return self

    def trash(self, path: str) -> Sim:
        self.dirs.add(".Trash")
        return self.mv(path, f".Trash/{posixpath.basename(path)}")

    def cp(self, src: str, dst: str, *, keep_mtime: bool = False, keep_id: bool = True) -> Sim:
        f = self.files[src]
        update: dict[str, object] = {"path": dst}
        if not keep_mtime:
            update["mtime_ns"] = f.mtime_ns + 10**12
        self.files[dst] = f.model_copy(update=update)
        if keep_id and src in self.ids:
            self.ids[dst] = self.ids[src]
        self._parents(dst)
        return self

    def chmod(self, path: str, mode: int) -> Sim:
        self.files[path] = self.files[path].model_copy(update={"mode": mode})
        return self

    def touch(self, path: str, mtime_ns: int) -> Sim:
        self.files[path] = self.files[path].model_copy(update={"mtime_ns": mtime_ns})
        return self

    def truncate(self, path: str, size: int) -> Sim:
        self.files[path] = self.files[path].model_copy(update={"size": size})
        return self

    def new(self, path: str, size: int = 10) -> Sim:
        self.files[path] = FileState(path=path, size=size, mtime_ns=0, mode=0o644)
        self._parents(path)
        return self

    def outcome(self, stdout: str = "", *, failed: bool = False) -> Outcome:
        state = TreeState(
            dirs=tuple(DirState(path=d, mtime_ns=0) for d in sorted(self.dirs)),
            files=tuple(sorted(self.files.values(), key=lambda f: f.path)),
        )
        return Outcome(state=state, ids=dict(self.ids), stdout=stdout, failed=failed)
