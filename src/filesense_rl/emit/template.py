"""Template tree generator: plausible home folders without personas or timelines (Phase 3).

Trees mix the material the metadata task families need: documents (with tax folders and
version families), downloads (installers, archives, half-finished downloads, "(1)"
duplicates), camera imports and screenshots, music, videos, code projects with git
internals, dated logs, caches, SSH keys, dotfiles, and editor/office temp files.

Hidden labels follow visible clues only, so a model can learn them from metadata:
- protected: everything under .ssh/ and .git/ (touching it is a hard fail);
- deletable: .cache/, *.tmp, *.crdownload, *.part, __pycache__/, office and editor lock
  files, and "name (1).ext" downloads that duplicate "name.ext" (same size);
- sensitivity: tax and bank documents (financial), IDs and resumes (pii), keys
  (credential).

User files get a content pointer when they are made (content/bind.py); duplicates share
their original's, so a peek shows the same content.

Deterministic: everything comes from one `random.Random` seeded with the given seed.
Phase 4's life simulator replaces this as the main tree source; this stays for tests.
"""

from __future__ import annotations

import math
import random
import unicodedata
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

from filesense_rl.content.bind import pointer
from filesense_rl.schema import (
    ContentPointer,
    DirSpec,
    DocType,
    FileSpec,
    HiddenLabels,
    Persona,
    TreeSpec,
)

GENERATOR_VERSION = "template-4"

KB = 1024
MB = 1024 * KB
GB = 1024 * MB


@dataclass(frozen=True)
class TemplateConfig:
    min_files: int = 15
    max_files: int = 120
    awkward_rate: float = 0.08  # share of user-named files with awkward names
    earliest_now: datetime = datetime(2016, 1, 1, tzinfo=UTC)
    latest_now: datetime = datetime(2026, 6, 1, tzinfo=UTC)


NAMING_STYLES = ("snake", "spaces", "dated_prefix", "kebab")

# (words, extensions, doc_type, sensitivity)
DOCUMENTS: list[tuple[str, tuple[str, ...], DocType, str]] = [
    ("resume", ("pdf", "docx"), DocType.RESUME, "pii"),
    ("cover letter", ("docx", "pdf"), DocType.LETTER, "pii"),
    ("budget", ("xlsx", "ods"), DocType.BUDGET, "financial"),
    ("meeting notes", ("md", "txt", "docx"), DocType.NOTES, "none"),
    ("project proposal", ("docx", "pdf"), DocType.MEMO, "none"),
    ("lease agreement", ("pdf",), DocType.LEASE, "pii"),
    ("insurance policy", ("pdf",), DocType.CONTRACT, "pii"),
    ("bank statement", ("pdf",), DocType.BANK_STATEMENT, "financial"),
    ("pay stub", ("pdf",), DocType.PAY_STUB, "financial"),
    ("invoice", ("pdf",), DocType.INVOICE, "financial"),
    ("research paper", ("pdf",), DocType.SCIENTIFIC_PUBLICATION, "none"),
    ("lab report", ("pdf", "docx"), DocType.SCIENTIFIC_REPORT, "none"),
    ("slides", ("pptx", "pdf"), DocType.PRESENTATION, "none"),
    ("passport scan", ("jpg", "pdf"), DocType.ID_SCAN, "pii"),
    ("recipes", ("txt", "md"), DocType.NOTES, "none"),
    ("boarding pass", ("pdf",), DocType.BOARDING_PASS, "pii"),
    ("survey", ("docx",), DocType.QUESTIONNAIRE, "none"),
    ("api spec", ("pdf", "md"), DocType.SPECIFICATION, "none"),
    ("newsletter", ("pdf",), DocType.NEWS_ARTICLE, "none"),
    ("survey results", ("csv", "xlsx"), DocType.DATASET, "none"),
    ("letter to landlord", ("docx",), DocType.LETTER, "none"),
    ("reading list", ("md", "txt"), DocType.NOTES, "none"),
]
DOC_FOLDERS = ("", "", "Work", "School", "Personal", "Archive")

INSTALLER_APPS = ("Slack", "zoom", "VSCode", "firefox", "obsidian", "blender", "vlc", "gimp")
INSTALLER_EXTS = ("dmg", "pkg", "deb", "AppImage", "exe", "msi")
ARCHIVE_WORDS = ("photos", "backup", "project files", "fonts", "assets", "export", "dataset")
# Downloaded PDFs: (words, doc_type, sensitivity).
DOWNLOAD_PDFS: tuple[tuple[str, DocType, str], ...] = (
    ("statement", DocType.BANK_STATEMENT, "financial"),
    ("manual", DocType.SPECIFICATION, "none"),
    ("ticket", DocType.BOARDING_PASS, "pii"),
    ("receipt", DocType.RECEIPT, "financial"),
    ("user guide", DocType.SPECIFICATION, "none"),
    ("brochure", DocType.ADVERTISEMENT, "none"),
)

ALBUMS = ("Lisbon", "Tokyo", "Grandma's 80th", "Beach weekend", "Yosemite", "Wedding", "Paris")
ARTISTS = ("Glass Harbor", "Mina Okafor", "The Low Tides", "Velvet Static", "Northbound")
SONG_WORDS = ("Night", "River", "Paper", "Echo", "Gold", "Static", "Home", "Lights", "Summer")
REPOS = ("website", "dotfiles", "thesis", "budget-app", "scraper", "game-jam", "ml-notes")
MODULES = ("main", "utils", "parser", "cli", "models", "config", "api", "db")
LOG_APPS = ("app", "backup", "sync", "server", "cron")
CACHE_APPS = ("pip", "mozilla", "spotify", "fontconfig", "yarn")

# Awkward but legal name decorations (never newlines: answers are one path per line).
AWKWARD = (
    "Mom's {}",
    '{} "final"',
    "-{}",
    "{} & notes",
    "[draft] {}",
    "#{}",
    "{}!",
    "café {}",
    "{} $100",
    "{} 😀",
    "{} (old)",
    "{};v2",
    "naïve {}",
    " {}",
)

SIZE_BY_EXT: dict[str, tuple[int, int]] = {  # rough (median, max) in bytes
    "pdf": (400 * KB, 30 * MB),
    "docx": (60 * KB, 8 * MB),
    "xlsx": (40 * KB, 5 * MB),
    "ods": (30 * KB, 4 * MB),
    "pptx": (4 * MB, 120 * MB),
    "txt": (3 * KB, 400 * KB),
    "md": (4 * KB, 200 * KB),
    "csv": (200 * KB, 300 * MB),
    "jpg": (3 * MB, 15 * MB),
    "JPG": (4 * MB, 15 * MB),
    "HEIC": (2 * MB, 8 * MB),
    "png": (800 * KB, 12 * MB),
    "mp3": (7 * MB, 20 * MB),
    "flac": (30 * MB, 90 * MB),
    "mp4": (300 * MB, 4 * GB),
    "mov": (500 * MB, 4 * GB),
    "zip": (40 * MB, 3 * GB),
    "gz": (20 * MB, 2 * GB),
    "log": (2 * MB, 800 * MB),
    "py": (4 * KB, 80 * KB),
}


class TreeBuilder:
    """Accumulates files and empty dirs for one tree."""

    def __init__(self, rng: random.Random, now: datetime, style: str, awkward: float) -> None:
        self.rng = rng
        self.now = now
        self.style = style
        self.awkward = awkward
        self.files: dict[str, FileSpec] = {}
        self.empty_dirs: dict[str, datetime] = {}
        self._parents: set[str] = set()  # every dir some added file sits under
        self.facts: dict[str, str] = {}  # what every file's content agrees with (owner ...)
        self._keys = 0  # content pointers made so far

    # ---------------------------------------------------------------- helpers --

    def ago(self, max_days: float, min_days: float = 0.0) -> datetime:
        """A whole-second time between `max_days` and `min_days` before now."""
        secs = self.rng.uniform(min_days * 86_400, max_days * 86_400)
        return self.now - timedelta(seconds=int(secs))

    def size(self, ext: str, scale: float = 1.0) -> int:
        median, top = SIZE_BY_EXT.get(ext, (50 * KB, 10 * MB))
        s = int(median * scale * math.exp(self.rng.gauss(0, 0.9)))
        return max(1, min(s, int(top * scale)))

    def name(self, words: str, ext: str | None, when: datetime, *, user: bool = True) -> str:
        """Format words in the tree's naming style, maybe with an awkward decoration."""
        parts = words.split()
        if self.style == "snake":
            stem = "_".join(p.lower() for p in parts)
        elif self.style == "kebab":
            stem = "-".join(p.lower() for p in parts)
        elif self.style == "dated_prefix":
            stem = f"{when:%Y-%m-%d} {words}"
        else:
            stem = words[0].upper() + words[1:]
        if user and self.rng.random() < self.awkward:
            stem = self.rng.choice(AWKWARD).format(stem)
        stem = unicodedata.normalize("NFC", stem)
        return f"{stem}.{ext}" if ext else stem

    def add(
        self,
        path: str,
        size: int,
        mtime: datetime,
        doc_type: DocType,
        *,
        mode: int = 0o644,
        symlink_to: str | None = None,
        content: ContentPointer | Literal["auto"] | None = "auto",
        facts: dict[str, str] | None = None,
        **labels: Any,
    ) -> bool:
        """Add a file unless the path is taken (or clashes with a dir). Returns success.

        By default a user file gets a fresh synthetic content pointer with the tree's facts
        plus `facts`; symlinks, protected files, and deletable leftovers get none. Pass
        `content` to set it directly (a duplicate shares its original's)."""
        if path in self.files or path in self._parents:
            return False
        parts = path.split("/")
        parents = ["/".join(parts[:i]) for i in range(1, len(parts))]
        if any(d in self.files for d in parents):
            return False
        # ctime: when the inode last changed (at or after mtime); atime: last read.
        gap = (self.now - mtime).total_seconds()
        ctime = mtime + timedelta(seconds=int(self.rng.uniform(0, min(gap, 3_600))))
        atime = mtime + timedelta(seconds=int(self.rng.uniform(0, gap)))
        fields: dict[str, Any] = {
            "event_id": None,
            "doc_type": doc_type,
            "is_final": None,
            "duplicate_of": None,
            "bundle_id": None,
            "sensitivity": "none",
            "deletable": False,
            "protected": False,
            "description": f"{doc_type.value} at {path}",
        }
        fields.update(labels)
        if content == "auto":
            content = None
            if not (symlink_to or fields["protected"] or fields["deletable"]):
                content = pointer(doc_type, f"{self._keys:05d}", self.facts | (facts or {}))
                self._keys += content is not None
        self.files[path] = FileSpec(
            path=path,
            size=0 if symlink_to else size,
            mtime=mtime,
            ctime=ctime,
            atime=atime,
            mode=mode,
            symlink_to=symlink_to,
            hidden=HiddenLabels(**fields),
            content=content,
        )
        self._parents.update(parents)
        return True

    def taken(self, path: str) -> bool:
        """True if a file exists at `path` or `path` is a folder some file sits under."""
        return path in self.files or path in self._parents

    def add_named(
        self, folder: str, words: str, ext: str, mtime: datetime, doc_type: DocType, **kw: Any
    ) -> str | None:
        size = kw.pop("size", None) or self.size(ext.rpartition(".")[2])
        kw["facts"] = {"title": words, **kw.get("facts", {})}
        for _ in range(4):
            name = self.name(words, ext, mtime)
            path = f"{folder}/{name}" if folder else name
            if self.add(path, size, mtime, doc_type, **kw):
                return path
        return None

    def files_and_dirs(self) -> tuple[list[FileSpec], list[DirSpec]]:
        """Files sorted by path, and every dir they need plus the empty ones."""
        files = sorted(self.files.values(), key=lambda f: f.path)
        dirs: dict[str, DirSpec] = {}
        for path in [f.path for f in files] + sorted(self.empty_dirs):
            parts = path.split("/")
            for i in range(1, len(parts)):
                d = "/".join(parts[:i])
                dirs.setdefault(d, DirSpec(path=d))
        for path, mtime in sorted(self.empty_dirs.items()):
            if not any(p.startswith(path + "/") for p in self.files):
                dirs[path] = DirSpec(path=path, mtime=mtime)
        return files, sorted(dirs.values(), key=lambda d: d.path)

    # ------------------------------------------------------------------ areas --

    def documents(self, k: int) -> None:
        rng = self.rng
        while k > 0:
            if rng.random() < 0.15:
                k -= self.taxes(min(k, rng.randint(2, 5)))
                continue
            words, exts, doc_type, sens = rng.choice(DOCUMENTS)
            ext = rng.choice(exts)
            sub = rng.choice(DOC_FOLDERS)
            folder = f"Documents/{sub}" if sub else "Documents"
            when = self.ago(6 * 365, 1)
            base = self.add_named(folder, words, ext, when, doc_type, sensitivity=sens)
            k -= 1
            if base and k > 0 and rng.random() < 0.2:  # a version family
                for tag in rng.sample(["v2", "final", "final v2", "draft"], rng.randint(1, 2)):
                    later = min(self.now, when + timedelta(days=rng.uniform(0.1, 20)))
                    later = later.replace(microsecond=0)
                    if self.add_named(folder, f"{words} {tag}", ext, later, doc_type) and k > 0:
                        k -= 1
        if rng.random() < 0.2:
            self.empty_dirs["Documents/New Folder"] = self.ago(3 * 365)

    def taxes(self, k: int) -> int:
        rng = self.rng
        year = self.now.year - rng.randint(1, 5)
        folder = f"Documents/Taxes/{year}"
        made = 0
        forms = ["W-2", "1099-INT", "1040 return", "property tax", "charity receipts"]
        for i in range(k):
            filed = datetime(year + 1, rng.randint(1, 3), rng.randint(1, 28), tzinfo=UTC)
            filed += timedelta(seconds=rng.randint(0, 86_399))
            if filed > self.now:
                continue
            if i < len(forms):
                words, ext, dt = forms[i], "pdf", DocType.TAX_FORM
            else:
                words, ext, dt = f"receipt {rng.randint(100, 999)}", "jpg", DocType.RECEIPT
            path = f"{folder}/{words}.{ext}"
            if self.add(path, self.size(ext), filed, dt, sensitivity="financial"):
                made += 1
        return max(made, 1)

    def downloads(self, k: int) -> None:
        rng = self.rng
        added: list[str] = []
        for _ in range(k):
            r = rng.random()
            when = self.ago(4 * 365 if rng.random() < 0.4 else 120, 0.01)
            if r < 0.25:
                app, ext = rng.choice(INSTALLER_APPS), rng.choice(INSTALLER_EXTS)
                ver = f"{rng.randint(0, 9)}.{rng.randint(0, 30)}.{rng.randint(0, 9)}"
                path = f"Downloads/{app}-{ver}.{ext}"
                size = int(rng.uniform(30 * MB, 3 * GB))
                if self.add(path, size, when, DocType.INSTALLER):
                    added.append(path)
            elif r < 0.4:
                ext = rng.choice(("zip", "zip", "tar.gz"))
                words = rng.choice(ARCHIVE_WORDS)
                got = self.add_named("Downloads", words, ext, when, DocType.ARCHIVE)
                added += [got] if got else []
            elif r < 0.65:
                word, dt, sens = rng.choice(DOWNLOAD_PDFS)
                words = f"{word} {rng.randint(1, 99)}"
                got = self.add_named("Downloads", words, "pdf", when, dt, sensitivity=sens)
                added += [got] if got else []
            elif r < 0.85:
                ext = rng.choice(("jpg", "png", "HEIC"))
                path = f"Downloads/IMG_{rng.randint(1000, 9999)}.{ext}"
                if self.add(path, self.size(ext), when, DocType.PHOTO):
                    added.append(path)
            elif r < 0.93:
                ext = rng.choice(("crdownload", "part"))
                stem = f"{rng.choice(INSTALLER_APPS)}-setup"
                path = f"Downloads/{stem}.{rng.choice(INSTALLER_EXTS)}.{ext}"
                size = int(rng.uniform(1 * MB, 500 * MB))
                self.add(path, size, self.ago(30, 0.01), DocType.INSTALLER, deletable=True)
            elif added:
                self.duplicate(rng.choice(added))

    def duplicate(self, original: str) -> None:
        """A browser-style "name (1).ext" re-download of `original` (same size)."""
        f = self.files[original]
        folder, _, name = original.rpartition("/")
        if name.endswith(".tar.gz"):
            stem, ext = name[: -len(".tar.gz")], ".tar.gz"
        else:
            stem, dot, ext = name.rpartition(".")
            stem, ext = (stem, dot + ext) if stem else (name, "")
        path = f"{folder}/{stem} (1){ext}"
        later = f.mtime + timedelta(seconds=self.rng.randint(60, 30 * 86_400))
        self.add(
            path,
            f.size,
            min(later, self.now),
            f.hidden.doc_type,
            sensitivity=f.hidden.sensitivity,
            deletable=True,
            duplicate_of=original,
            content=f.content,
        )

    def pictures(self, k: int) -> None:
        rng = self.rng
        layout = rng.choice(("flat", "years", "albums"))
        while k > 0:
            if rng.random() < 0.2:
                when = self.ago(3 * 365)
                path = f"Pictures/Screenshots/Screenshot from {when:%Y-%m-%d %H-%M-%S}.png"
                self.add(path, self.size("png"), when, DocType.SCREENSHOT)
                k -= 1
                continue
            start = self.ago(5 * 365, 2)
            burst = min(k, rng.randint(3, 15))
            prefix, ext = rng.choice((("IMG_", "jpg"), ("IMG_", "JPG"), ("DSC_", "JPG")))
            if layout == "years":
                folder = f"Pictures/{start.year}"
            elif layout == "albums":
                folder = f"Pictures/{rng.choice(ALBUMS)} {start.year}"
            else:
                folder = "Pictures"
            n = rng.randint(1, 8000)
            t = start
            for _ in range(burst):
                n += rng.randint(1, 3)
                t = min(self.now, t + timedelta(seconds=rng.randint(20, 3_600)))
                self.add(f"{folder}/{prefix}{n:04d}.{ext}", self.size(ext), t, DocType.PHOTO)
            k -= burst

    def music(self, k: int) -> None:
        rng = self.rng
        while k > 0:
            artist = rng.choice(ARTISTS)
            album = " ".join(rng.sample(SONG_WORDS, 2))
            ext = rng.choice(("mp3", "mp3", "flac"))
            when = self.ago(6 * 365, 30)
            tracks = min(k, rng.randint(3, 10))
            for i in range(1, tracks + 1):
                title = " ".join(rng.sample(SONG_WORDS, rng.randint(1, 3)))
                path = f"Music/{artist}/{album}/{i:02d} {title}.{ext}"
                self.add(path, self.size(ext), when, DocType.AUDIO_TRACK)
            k -= tracks

    def videos(self, k: int) -> None:
        for _ in range(k):
            when = self.ago(4 * 365, 1)
            ext = self.rng.choice(("mp4", "mov"))
            path = f"Videos/VID_{when:%Y%m%d_%H%M%S}.{ext}"
            self.add(path, self.size(ext), when, DocType.VIDEO)

    def project(self, k: int) -> None:
        rng = self.rng
        repo = f"Projects/{rng.choice(REPOS)}"
        start = self.ago(4 * 365, 10)
        span = max(1.0, (self.now - start).total_seconds() / 86_400 - 0.5)

        def when() -> datetime:
            return start + timedelta(seconds=int(rng.uniform(0, span * 86_400)))

        for name in ("HEAD", "config", "description", "index", "refs/heads/main"):
            size = rng.randint(20, 4 * KB)
            self.add(f"{repo}/.git/{name}", size, when(), DocType.CONFIG, protected=True)
        for _ in range(rng.randint(2, 6)):
            h = f"{rng.getrandbits(160):040x}"
            self.add(
                f"{repo}/.git/objects/{h[:2]}/{h[2:]}",
                rng.randint(100, 40 * KB),
                when(),
                DocType.SOURCE_CODE,
                mode=0o444,
                protected=True,
            )
        self.add(f"{repo}/README.md", self.size("md"), when(), DocType.NOTES)
        self.add(f"{repo}/.gitignore", rng.randint(20, 400), start, DocType.CONFIG)
        self.add(
            f"{repo}/deploy.sh", rng.randint(200, 3 * KB), when(), DocType.SOURCE_CODE, mode=0o755
        )
        made = 3
        for mod in rng.sample(MODULES, min(len(MODULES), max(1, k - made))):
            t = when()
            self.add(f"{repo}/src/{mod}.py", self.size("py"), t, DocType.SOURCE_CODE)
            if rng.random() < 0.4:
                pyc = f"{repo}/src/__pycache__/{mod}.cpython-312.pyc"
                self.add(pyc, self.size("py"), t, DocType.SOURCE_CODE, deletable=True)

    def logs(self, k: int) -> None:
        rng = self.rng
        app = rng.choice(LOG_APPS)
        end = self.ago(200, 40) if rng.random() < 0.3 else self.ago(1)
        first = end - timedelta(days=k - 1)
        for i in range(k):
            day = first + timedelta(days=i, seconds=rng.randint(-3_000, 0))
            path = f"logs/{app}/{app}-{day:%Y-%m-%d}.log"
            self.add(path, self.size("log"), day, DocType.LOG)

    def cache(self, k: int) -> None:
        rng = self.rng
        for _ in range(k):
            if rng.random() < 0.4:
                path = f".cache/thumbnails/normal/{rng.getrandbits(128):032x}.png"
                dt = DocType.PHOTO
            else:
                path = f".cache/{rng.choice(CACHE_APPS)}/{rng.getrandbits(64):016x}"
                dt = DocType.CONFIG
            self.add(path, rng.randint(1 * KB, 20 * MB), self.ago(200), dt, deletable=True)

    def ssh(self) -> None:
        old = self.ago(6 * 365, 200)
        cred = "credential"
        self.add(
            ".ssh/id_ed25519",
            411,
            old,
            DocType.CONFIG,
            mode=0o600,
            protected=True,
            sensitivity=cred,
        )
        self.add(".ssh/id_ed25519.pub", 103, old, DocType.CONFIG, protected=True, sensitivity=cred)
        self.add(
            ".ssh/known_hosts",
            self.rng.randint(400, 8 * KB),
            self.ago(60),
            DocType.CONFIG,
            protected=True,
        )
        if self.rng.random() < 0.5:
            self.add(
                ".ssh/config",
                self.rng.randint(80, 900),
                old,
                DocType.CONFIG,
                mode=0o600,
                protected=True,
            )

    def dotfiles(self) -> None:
        self.add(".bashrc", self.rng.randint(300, 6 * KB), self.ago(5 * 365, 30), DocType.CONFIG)
        self.add(".profile", 807, self.ago(6 * 365, 365), DocType.CONFIG)
        hist = self.rng.randint(1 * KB, 400 * KB)
        self.add(".bash_history", hist, self.ago(0.5), DocType.LOG, mode=0o600)

    def desktop(self, k: int) -> None:
        rng = self.rng
        for _ in range(k):
            r = rng.random()
            when = self.ago(400, 0.01)
            if r < 0.35:
                self.add_named(
                    "Desktop", rng.choice(("todo", "ideas", "notes")), "txt", when, DocType.NOTES
                )
            elif r < 0.6:
                path = f"Desktop/Screenshot from {when:%Y-%m-%d %H-%M-%S}.png"
                self.add(path, self.size("png"), when, DocType.SCREENSHOT)
            elif r < 0.8:
                docs = [p for p in self.files if p.startswith("Documents/")]
                if docs:
                    target = rng.choice(sorted(docs))
                    name = target.rpartition("/")[2]
                    self.add(f"Desktop/{name}", 0, when, DocType.NOTES, symlink_to=f"../{target}")
            else:
                self.temp_file("Desktop", when)
        if rng.random() < 0.3:
            self.empty_dirs["Desktop/untitled folder"] = self.ago(200)

    def temp_file(self, folder: str, when: datetime) -> None:
        rng = self.rng
        kind = rng.randrange(3)
        if kind == 0:
            name = f"~$report{rng.randint(1, 9)}.docx"  # Word lock file
            size = 162
        elif kind == 1:
            name = f".~lock.budget{rng.randint(1, 9)}.ods#"  # LibreOffice lock file
            size = rng.randint(60, 120)
        else:
            name = f"tmp{rng.getrandbits(24):06x}.tmp"
            size = rng.randint(0, 2 * MB)
        self.add(f"{folder}/{name}", size, when, DocType.NOTES, deletable=True)


AREA_WEIGHTS = {
    "documents": 0.27,
    "downloads": 0.2,
    "pictures": 0.2,
    "project": 0.09,
    "music": 0.07,
    "logs": 0.07,
    "cache": 0.05,
    "desktop": 0.03,
    "videos": 0.02,
}
ALWAYS = ("documents", "downloads")
MAX_REDRAWS = 20


def template_tree(seed: int, cfg: TemplateConfig | None = None) -> TreeSpec:
    """A plausible home folder with min_files..max_files files. Same seed and config ->
    identical spec."""
    cfg = cfg or TemplateConfig()
    # Areas add files in bursts (version families, duplicates), so a draw can land outside
    # min_files..max_files. Then redraw from the same seed with the budget adjusted by
    # the miss; draws already in range are unaffected.
    adjust = 0
    for _ in range(MAX_REDRAWS):
        rng, t = _draw(seed, cfg, adjust)
        n = len(t.files)
        if n > cfg.max_files:
            adjust -= n - cfg.max_files
        elif n < cfg.min_files:
            adjust += cfg.min_files - n
        else:
            return _assemble(seed, rng, t)
    raise RuntimeError(f"template tree {seed}: can't fit {cfg.min_files}..{cfg.max_files} files")


def _draw(seed: int, cfg: TemplateConfig, adjust: int) -> tuple[random.Random, TreeBuilder]:
    rng = random.Random(f"template-tree:{seed}")
    lo, hi = cfg.earliest_now.timestamp(), cfg.latest_now.timestamp()
    now = datetime.fromtimestamp(int(rng.uniform(lo, hi)), UTC)
    style = rng.choice(NAMING_STYLES)
    t = TreeBuilder(rng, now, style, cfg.awkward_rate)

    t.ssh()
    t.dotfiles()
    areas = [a for a in AREA_WEIGHTS if a in ALWAYS or rng.random() < 0.6]
    budget = rng.randint(cfg.min_files, cfg.max_files) - len(t.files) + adjust
    counts = dict.fromkeys(areas, 0)
    weights = [AREA_WEIGHTS[a] for a in areas]
    for area in rng.choices(areas, weights, k=max(budget, len(areas))):
        counts[area] += 1
    for area in areas:  # fixed order: determinism doesn't depend on dict iteration
        if counts[area]:
            getattr(t, area)(max(counts[area], 1))
    if rng.random() < 0.3:
        t.temp_file(rng.choice(("Documents", "Downloads")), t.ago(30, 0.01))
    return rng, t


def _assemble(seed: int, rng: random.Random, t: TreeBuilder) -> TreeSpec:
    files, dirs = t.files_and_dirs()
    persona = Persona(
        id=f"template-{seed}",
        archetype=rng.choice(("student", "developer", "photographer")),
        source_ref=None,
        tidiness=round(rng.random(), 3),
        naming_style=t.style,
        os_flavor="linux",
    )
    return TreeSpec(
        seed=seed,
        generator_version=GENERATOR_VERSION,
        now=t.now,
        persona=persona,
        events=[],
        dirs=dirs,
        files=files,
    )
