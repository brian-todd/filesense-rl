"""Life-simulator trees: persona -> timeline -> files for each event -> TreeSpec.

Every file an event produces carries that event's id, a doc_type, and a sensitivity,
set here when the file is made. Background files (installers, caches, dotfiles, SSH
keys, desktop clutter) have no event. Labels that one-shot tasks rely on follow the
same visible clues as the template generator: protected = .ssh/ and .git/; deletable =
caches, temp and lock files, partial downloads, __pycache__, and "name (1)" copies.

Noise (noise/apply.py) then renames, re-dates, and duplicates some user files.

Monthly paperwork (bank and credit card statements, utility and phone bills) is
background too: it belongs to accounts, not events. A tidy persona files it by account
and year; a messy one leaves it in Downloads under the issuer's download name.

Tidiness decides placement: a tidy persona files an event's documents under a home
such as Documents/Taxes/2024/; a messy one leaves them in Downloads, Desktop, or the
Documents root.

The file budget is split across events by type weight. Some types are capped (a tax
year has only so many forms); the rest are elastic (photos, music, code) and absorb
the remainder. Draws that land outside the configured file range are redrawn with an
adjusted budget, as in the template generator.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta
from typing import Any

from filesense_rl.emit.template import KB, MB, TreeBuilder
from filesense_rl.noise.apply import apply_noise
from filesense_rl.schema import DocType, Event, Persona, TreeSpec
from filesense_rl.schema.config import GenConfig, TreeConfig
from filesense_rl.world.names import RECIPES, NameBank, clean
from filesense_rl.world.persona import Owner, make_persona, sample_now
from filesense_rl.world.timeline import make_timeline

GENERATOR_VERSION = "life-4"

PRESETS: dict[str, GenConfig] = {
    "small": GenConfig(tree=TreeConfig(target_files=(30, 150), max_depth=6)),
    "full": GenConfig(),
}

AWKWARD_RATE = 0.05
BACKGROUND_SHARE = 0.15
MAX_REDRAWS = 20
FILES_PER_EVENT = 8  # rough mean when the budget can't cover every event

# Budget weight per event type, and a cap on files per event (None = elastic).
BUDGET: dict[str, tuple[float, int | None]] = {
    "trip": (3.0, None),
    "celebration": (1.5, None),
    "freelance_client": (2.0, None),
    "hobby": (2.0, None),
    "project": (2.5, None),
    "school_term": (2.0, 40),
    "job": (1.5, 30),
    "tax_year": (1.0, 10),
    "move": (0.8, 10),
    "purchase": (0.4, 3),
    "medical": (0.4, 4),
}

PHONES = ("iphone", "pixel", "samsung")
PHONE_MODELS = {"iphone": "Apple iPhone 13", "pixel": "Google Pixel 7", "samsung": "Samsung S22"}
CAMERAS = (("DSC_", "NEF"), ("_DSC", "ARW"), ("IMG_", "CR3"))
CAMERA_MODELS = {"NEF": "Nikon Z 6II", "ARW": "Sony ILCE-7M3", "CR3": "Canon EOS R6"}
# Photo scenes (content/adapters/open_images.py) for a photographer's client shoots.
SHOOT_SCENES = {
    "wedding": "wedding",
    "engagement": "wedding",
    "family portraits": "group",
    "maternity": "group",
    "headshots": "group",
    "event": "party",
    "real estate": "room",
}
CODE_EXT = {"python": "py", "javascript": "js", "go": "go", "rust": "rs"}
MANIFEST = {
    "python": "pyproject.toml",
    "javascript": "package.json",
    "go": "go.mod",
    "rust": "Cargo.toml",
}
MODULE_HEADS = (
    "user",
    "auth",
    "cache",
    "parser",
    "api",
    "db",
    "config",
    "report",
    "export",
    "import",
    "sync",
    "queue",
    "search",
    "billing",
    "image",
    "event",
    "schedule",
    "metrics",
)
MODULE_TAILS = ("", "_utils", "_models", "_service", "_client", "_store", "_handlers", "_views")
SIZES = {"NEF": (25 * MB, 60 * MB), "ARW": (24 * MB, 60 * MB), "CR3": (28 * MB, 60 * MB)}
MESSY = ("Downloads", "Downloads", "Desktop", "Documents")
REDOWNLOAD_RATE = 0.08  # messy statements downloaded twice ("name (1).pdf")

# Monthly accounts: (kind, chance the persona has one, doc_type, tidy file word,
# the issuer's download-name patterns; {d} is the closing date, {n} a random number).
ACCOUNTS: tuple[tuple[str, float, DocType, str, tuple[str, ...]], ...] = (
    (
        "bank",
        1.0,
        DocType.BANK_STATEMENT,
        "statement",
        ("eStmt_{d:%Y-%m-%d}", "Statement_{d:%m%y}", "{d:%m%d%Y}_statement", "{d:%Y%m%d}-stmt"),
    ),
    (
        "card",
        0.8,
        DocType.CREDIT_CARD_STATEMENT,
        "statement",
        ("Statement Closing {d:%Y-%m-%d}", "{d:%Y-%m-%d}_card_statement", "eStatement_{d:%b%Y}"),
    ),
    ("utility", 0.7, DocType.INVOICE, "bill", ("bill_{d:%Y-%m}", "{d:%Y%m%d}_statement")),
    ("phone", 0.6, DocType.INVOICE, "bill", ("invoice_{n}", "Bill_{d:%b_%Y}", "{n}-{d:%m%y}")),
)


def _dt(d: date) -> datetime:
    return datetime(d.year, d.month, d.day, tzinfo=UTC)


class LifeBuilder(TreeBuilder):
    def __init__(
        self,
        rng: random.Random,
        now: datetime,
        persona: Persona,
        owner: Owner,
        names: NameBank,
        events: list[Event],
        max_depth: int,
    ) -> None:
        super().__init__(rng, now, persona.naming_style, AWKWARD_RATE)
        self.persona = persona
        self.owner = owner
        self.names = names
        self.events = events
        self.max_depth = max_depth
        self.phone = rng.choice(PHONES)
        self.camera = rng.choice(CAMERAS)
        self.shot = rng.randint(1, 4000)  # the camera/phone frame counter
        self.used: set[str] = set()  # event ids that produced at least one file
        self.facts = {"owner": owner.name, "phone": PHONE_MODELS[self.phone]}

    # ---------------------------------------------------------------- helpers --

    def add(self, path: str, size: int, mtime: datetime, doc_type: DocType, **kw: Any) -> bool:
        if path.count("/") + 1 > self.max_depth:
            return False
        mtime = min(mtime, self.now).replace(microsecond=0)
        ok = super().add(path, size, mtime, doc_type, **kw)
        if ok and kw.get("event_id"):
            self.used.add(kw["event_id"])
        return ok

    def tidy(self) -> bool:
        return self.rng.random() < self.persona.tidiness

    def home(self, tidy_folder: str) -> str:
        """Where an event's documents go: its tidy home, or somewhere messy."""
        return tidy_folder if self.tidy() else self.rng.choice(MESSY)

    def during(self, ev: Event, lo: float = 0.0, hi: float = 1.0) -> datetime:
        """A whole second at fraction lo..hi of the event (negative = before it), at a
        waking hour, and never after now."""
        days = (ev.end - ev.start).days
        day = math.floor(self.rng.uniform(lo, hi) * (days + 1))
        t = _dt(ev.start) + timedelta(days=min(day, days) if hi <= 1 else day)
        t += timedelta(seconds=self.rng.randint(7 * 3_600, 23 * 3_600))  # time of day
        return min(t, self.now - timedelta(seconds=self.rng.randint(60, 3_600)))

    def doc(
        self,
        ev: Event | None,
        folder: str,
        words: str,
        ext: str,
        doc_type: DocType,
        when: datetime,
        sensitivity: str = "none",
        **kw: Any,
    ) -> str | None:
        words = clean(words)
        where = f" in {ev.type} {ev.id}" if ev else ""
        return self.add_named(
            folder,
            words,
            ext,
            min(when, self.now),
            doc_type,
            event_id=ev.id if ev else None,
            sensitivity=sensitivity,
            description=f"{doc_type.value}{where}: {words}",
            **kw,
        )

    def photo_name(self, when: datetime) -> str:
        self.shot += self.rng.randint(1, 3)
        if self.phone == "iphone":
            return f"IMG_{self.shot % 10_000:04d}.{self.rng.choice(('HEIC', 'HEIC', 'JPG'))}"
        if self.phone == "pixel":
            return f"PXL_{when:%Y%m%d_%H%M%S}{self.rng.randint(0, 999):03d}.jpg"
        return f"{when:%Y%m%d_%H%M%S}.jpg"

    def scene(self, ev: Event) -> str | None:
        """What a phone photo taken during `ev` shows, for picking a real photo."""
        a, choice = ev.attrs, self.rng.choice
        if ev.type == "trip":
            if a["purpose"] == "wedding":
                return "wedding"
            return choice(("city", "city", "beach", "food", "mountain", "group"))
        if ev.type == "celebration":
            return "wedding" if a["occasion"] == "wedding" else choice(("party", "party", "group"))
        if ev.type == "move":
            return "room"
        if ev.type == "hobby":
            return {"cooking": "food", "hiking": "mountain"}.get(a["hobby"])
        return None

    def photos(self, ev: Event, folder: str, k: int, lo: float = 0.0, hi: float = 1.0) -> int:
        """A burst of phone photos (and the odd video) taken during `ev`."""
        made = 0
        times = sorted(self.during(ev, lo, hi) for _ in range(k))
        for i, t in enumerate(times):
            if i % 15 == 14:
                name, dt, ext = f"VID_{t:%Y%m%d_%H%M%S}.mp4", DocType.VIDEO, "mp4"
            else:
                name, dt = self.photo_name(t), DocType.PHOTO
                ext = name.rpartition(".")[2]
            label = f"{dt.value} in {ev.type} {ev.id}"
            scene = self.scene(ev) if dt == DocType.PHOTO else None
            ok = self.add(
                f"{folder}/{name}",
                self.size(ext),
                t,
                dt,
                event_id=ev.id,
                description=label,
                facts={"scene": scene} if scene else None,
            )
            made += ok
        return made

    def camera_folder(self, ev: Event, tidy_folder: str) -> str:
        if self.tidy():
            return tidy_folder
        # Messy, but phone sync and photo exports usually still split by date.
        start = ev.start
        return self.rng.choice(
            (
                f"Pictures/Photos from {start.year}",
                f"Pictures/{start.year}",
                f"Pictures/InstantUpload/{start.year}/{start.month:02d}",  # sync by month
                "Pictures/Camera Roll",
                "Pictures",
            )
        )

    # ----------------------------------------------------------------- events --

    def on_trip(self, ev: Event, k: int) -> int:
        loc, purpose, year = ev.attrs["location"], ev.attrs["purpose"], ev.start.year
        folder = self.home(f"Documents/Travel/{year} {loc}")
        booked = self.during(ev, -2.0, -0.5)
        made = 0
        core: list[tuple[str, str, DocType, str]] = []
        if purpose != "road trip":
            core += [
                (f"boarding pass {loc}", "pdf", DocType.BOARDING_PASS, "pii"),
                (f"boarding pass return {loc}", "pdf", DocType.BOARDING_PASS, "pii"),
            ]
        core.append((f"hotel confirmation {loc}", "pdf", DocType.INVOICE, "financial"))
        if purpose == "conference":
            core.append((f"{loc} conference talk", "pdf", DocType.PRESENTATION, "none"))
        else:
            core.append(
                (f"{loc} itinerary", self.rng.choice(("md", "docx")), DocType.NOTES, "none")
            )
        for words, ext, dt, sens in core[:k]:
            made += self.doc(ev, folder, words, ext, dt, booked, sens) is not None
        label = f"{loc} {purpose}" if purpose in ("wedding", "conference") else loc
        pics = self.camera_folder(ev, f"Pictures/{year}/{label}")
        return made + self.photos(ev, pics, k - made)

    def on_celebration(self, ev: Event, k: int) -> int:
        occ, who, year = ev.attrs["occasion"], ev.attrs["person"], ev.start.year
        made = 0
        if k > 0:
            before = self.during(ev, -10.0, -1.0)
            made += (
                self.doc(ev, "Downloads", f"{who} {occ} invitation", "pdf", DocType.LETTER, before)
                is not None
            )
        if k > 6 and occ in ("wedding", "birthday", "reunion"):
            folder = self.home("Documents/Events")
            made += (
                self.doc(
                    ev,
                    folder,
                    f"{who} {occ} guest list",
                    "xlsx",
                    DocType.DATASET,
                    self.during(ev, -5.0, 0.0),
                    "pii",
                )
                is not None
            )
        pics = self.camera_folder(ev, f"Pictures/{year}/{who}'s {occ}")
        return made + self.photos(ev, pics, k - made)

    def on_freelance_client(self, ev: Event, k: int) -> int:
        if self.persona.archetype == "photographer":
            return self.shoot(ev, k)
        client, service = ev.attrs["client"], ev.attrs["service"]
        folder = self.home(f"Documents/Clients/{client}")
        made = 0
        docs = [
            (f"{client} contract", "pdf", DocType.CONTRACT, "pii", 0.0),
            (f"{client} {service} spec", "md", DocType.SPECIFICATION, "none", 0.1),
            (f"{client} kickoff notes", "md", DocType.NOTES, "none", 0.05),
        ]
        months = max(1, (ev.end - ev.start).days // 30)
        docs += [
            (f"invoice {client} {i + 1:02d}", "pdf", DocType.INVOICE, "financial", (i + 1) / months)
            for i in range(months)
        ]
        for words, ext, dt, sens, at in docs[: min(k, 10)]:
            made += self.doc(ev, folder, words, ext, dt, self.during(ev, at, at), sens) is not None
        if k > made:
            slug = clean(client).lower().replace(" ", "-").replace(",", "")
            made += self.code(
                ev, f"Projects/{slug}-{service.replace(' ', '-').lower()}", "javascript", k - made
            )
        return made

    def shoot(self, ev: Event, k: int) -> int:
        """A photographer's client job: paperwork, RAW+XMP pairs, and exported JPGs."""
        client, service = ev.attrs["client"], ev.attrs["service"]
        day = ev.start
        name = f"{day:%Y-%m-%d} {client} {service}"
        shoot = f"Pictures/Clients/{day.year}/{name}" if self.tidy() else f"Pictures/{name}"
        paper = self.home(f"Documents/Business/Clients/{client}")
        made = 0
        docs = [
            (f"{client} {service} contract", "pdf", DocType.CONTRACT, "pii", -0.5),
            (f"{client} invoice", "pdf", DocType.INVOICE, "financial", 0.9),
            (f"{client} questionnaire", "pdf", DocType.QUESTIONNAIRE, "pii", -0.3),
        ]
        for words, ext, dt, sens, at in docs[: min(k, 3)]:
            made += self.doc(ev, paper, words, ext, dt, self.during(ev, at, at), sens) is not None
        prefix, raw = self.camera
        t = self.during(ev, 0.0, 0.02)
        exports = 0
        scene = SHOOT_SCENES.get(service)
        shot_facts = {"camera": CAMERA_MODELS[raw], "client": client}
        shot_facts |= {"scene": scene} if scene else {}
        while made < k:
            self.shot += self.rng.randint(1, 4)
            stem = f"{prefix}{self.shot % 10_000:04d}"
            t = min(self.now, t + timedelta(seconds=self.rng.randint(2, 90)))
            bundle = f"{ev.id}:{stem}"
            lo, hi = SIZES[raw]
            label = f"photo in {ev.type} {ev.id}"
            ok = self.add(
                f"{shoot}/RAW/{stem}.{raw}",
                self.rng.randint(lo, hi),
                t,
                DocType.PHOTO,
                event_id=ev.id,
                bundle_id=bundle,
                description=label,
                facts=shot_facts,
            )
            made += ok
            if ok and made < k:
                edit = min(self.now, t + timedelta(days=self.rng.uniform(3, 14)))
                made += self.add(
                    f"{shoot}/RAW/{stem}.xmp",
                    self.rng.randint(4 * KB, 16 * KB),
                    edit,
                    DocType.CONFIG,
                    event_id=ev.id,
                    bundle_id=bundle,
                    description=f"config in {ev.type} {ev.id}: edit sidecar",
                )
            if ok and made < k and self.rng.random() < 0.3:
                exports += 1
                edit = min(self.now, t + timedelta(days=self.rng.uniform(5, 20)))
                export = f"{shoot}/Exports/{clean(client).replace(' ', '_')}_{exports:03d}.jpg"
                made += self.add(
                    export,
                    self.size("jpg", 1.5),
                    edit,
                    DocType.PHOTO,
                    event_id=ev.id,
                    description=label,
                    facts=shot_facts,
                )
        return made

    def on_hobby(self, ev: Event, k: int) -> int:
        hobby = ev.attrs["hobby"]
        if hobby == "music":
            return self.music_library(ev, k)
        made = 0
        if hobby == "cooking":
            folder = self.home("Documents/Recipes")
            for recipe in self.rng.sample(RECIPES, min(k, len(RECIPES))):
                when = self.during(ev, 0.0, 1.0)
                made += (
                    self.doc(
                        ev, folder, recipe, self.rng.choice(("md", "txt")), DocType.NOTES, when
                    )
                    is not None
                )
            return made + self.photos(ev, self.camera_folder(ev, "Pictures/Food"), k - made)
        if hobby == "running":
            folder = "Documents/Running" if self.tidy() else "Downloads"
            for _ in range(k):
                t = self.during(ev)
                made += self.add(
                    f"{folder}/{t:%Y-%m-%d} run.gpx",
                    self.rng.randint(40 * KB, 900 * KB),
                    t,
                    DocType.DATASET,
                    event_id=ev.id,
                    description=f"dataset in hobby {ev.id}: GPS track",
                )
            return made
        if hobby == "gaming":
            for _ in range(k):
                t = self.during(ev)
                path = f"Pictures/Screenshots/Screenshot from {t:%Y-%m-%d %H-%M-%S}.png"
                made += self.add(
                    path,
                    self.size("png"),
                    t,
                    DocType.SCREENSHOT,
                    event_id=ev.id,
                    description=f"screenshot in hobby {ev.id}: game",
                )
            return made
        # hiking: weekend photo bursts
        while made < k:
            n = min(k - made, self.rng.randint(4, 20))
            at = self.rng.random()
            when = self.during(ev, at, at)
            folder = self.camera_folder(ev, f"Pictures/Hikes/{when:%Y-%m-%d}")
            got = self.photos(ev, folder, n, at, at)
            made += got
            if not got:
                break
        return made

    def music_library(self, ev: Event, k: int) -> int:
        made = 0
        tidy = self.tidy()
        while made < k:
            artist, album = self.names.artist(), self.names.title(1, 2)
            ext = self.rng.choice(("mp3", "mp3", "flac", "m4a"))
            at = self.rng.random()
            when = self.during(ev, at, at)
            tracks = min(k - made, self.rng.randint(6, 14))
            got = 0
            for i in range(1, tracks + 1):
                title = self.names.title()
                path = (
                    f"Music/{artist}/{album}/{i:02d} {title}.{ext}"
                    if tidy
                    else f"Music/{artist} - {title}.{ext}"
                )
                got += self.add(
                    path,
                    self.size(ext if ext != "m4a" else "mp3"),
                    when,
                    DocType.AUDIO_TRACK,
                    event_id=ev.id,
                    description=f"audio_track in hobby {ev.id}: {artist}",
                    facts={"artist": artist, "album": album, "track": title, "number": str(i)},
                )
            made += got
            if not got:
                break
        return made

    def on_project(self, ev: Event, k: int) -> int:
        return self.code(ev, f"Projects/{ev.attrs['name']}", ev.attrs["language"], k)

    def code(self, ev: Event, repo: str, lang: str, k: int) -> int:
        """A git working tree: protected .git internals, sources, tests, docs, data."""
        if k <= 0:
            return 0
        ext = CODE_EXT[lang]
        rng = self.rng
        made = 0

        def put(rel: str, size: int, dt: DocType, **kw: Any) -> None:
            nonlocal made
            if made >= k:
                return
            kw.setdefault("description", f"{dt.value} in {ev.type} {ev.id}: {rel}")
            made += self.add(f"{repo}/{rel}", size, self.during(ev), dt, event_id=ev.id, **kw)

        put("README.md", self.size("md"), DocType.NOTES)
        for name in ("HEAD", "config", "description", "index", "refs/heads/main"):
            put(f".git/{name}", rng.randint(20, 4 * KB), DocType.CONFIG, protected=True)
        put(MANIFEST[lang], rng.randint(200, 3 * KB), DocType.CONFIG)
        put(".gitignore", rng.randint(20, 400), DocType.CONFIG)
        if rng.random() < 0.5:
            put("deploy.sh", rng.randint(200, 3 * KB), DocType.SOURCE_CODE, mode=0o755)
        pkg = ev.attrs.get("name", "app").replace("-", "_") if lang == "python" else "src"
        src = f"src/{pkg}" if lang == "python" else "src"
        mods = [h + t for h in MODULE_HEADS for t in MODULE_TAILS]
        rng.shuffle(mods)
        while made < k and mods:
            mod = mods.pop()
            r = rng.random()
            if r < 0.15:
                h = f"{rng.getrandbits(160):040x}"
                put(
                    f".git/objects/{h[:2]}/{h[2:]}",
                    rng.randint(100, 40 * KB),
                    DocType.SOURCE_CODE,
                    mode=0o444,
                    protected=True,
                )
            elif r < 0.25:
                put(f"tests/test_{mod}.{ext}", self.size("py"), DocType.SOURCE_CODE)
            elif r < 0.3:
                put(f"data/{mod}.csv", self.size("csv", 0.2), DocType.DATASET)
            elif r < 0.35:
                put(f"docs/{mod}.md", self.size("md"), DocType.NOTES)
            else:
                put(f"{src}/{mod}.{ext}", self.size("py"), DocType.SOURCE_CODE)
                if lang == "python" and rng.random() < 0.3:
                    put(
                        f"{src}/__pycache__/{mod}.cpython-312.pyc",
                        self.size("py"),
                        DocType.SOURCE_CODE,
                        deletable=True,
                    )
        return made

    def on_school_term(self, ev: Event, k: int) -> int:
        term = ev.attrs["term"]
        courses = [c.split(" | ") for c in ev.attrs["courses"].split("; ")]
        per = max(1, k // len(courses))
        made = 0
        for code, name, topic in courses:
            folder = self.home(f"Documents/School/{term}/{code} {name}")
            budget = min(per, k - made)
            facts = {"course": code, "course_name": name, "topic": topic}
            made += self.course(ev, folder, facts, budget)
        return made

    def course(self, ev: Event, folder: str, facts: dict[str, str], k: int) -> int:
        rng = self.rng
        code = facts["course"]
        items: list[Callable[[], int]] = []

        def one(words: str, ext: str, dt: DocType, at: float) -> Callable[[], int]:
            def make() -> int:
                when = self.during(ev, at, at)
                return self.doc(ev, folder, words, ext, dt, when, facts=facts) is not None

            return make

        items.append(one(f"{code} syllabus", "pdf", DocType.SPECIFICATION, 0.0))
        items.append(lambda: self.essay(ev, folder, facts))
        stem = code.split()[0]
        for i in range(1, 6):
            at = i / 7
            items.append(
                one(f"{code} lecture {i} notes", rng.choice(("md", "docx")), DocType.NOTES, at)
            )
            if stem in ("BIO", "CHEM", "PHYS", "ENVS"):
                items.append(one(f"{code} lab report {i}", "docx", DocType.SCIENTIFIC_REPORT, at))
            else:
                items.append(one(f"{code} problem set {i}", "pdf", DocType.NOTES, at))
            items.append(one(f"{code} slides week {i * 2}", "pdf", DocType.PRESENTATION, at))
        made = 0
        for item in items:
            if made >= k:
                break
            made += item()
        return made

    def essay(self, ev: Event, folder: str, facts: dict[str, str]) -> int:
        """A version family: drafts, then the submitted one (is_final)."""
        tags = self.rng.choice(
            (
                ["draft", "final"],
                ["draft", "v2", "final"],
                ["v1", "v2", "v3"],
                ["draft", "final", "final v2"],
            )
        )
        ext = self.rng.choice(("docx", "docx", "odt"))
        made = 0
        due = self.rng.uniform(0.6, 0.95)
        for i, tag in enumerate(tags):
            at = due - (len(tags) - 1 - i) * 0.03
            made += (
                self.doc(
                    ev,
                    folder,
                    f"{facts['course']} essay {facts['topic']} {tag}",
                    ext,
                    DocType.ESSAY,
                    self.during(ev, at, at),
                    is_final=i == len(tags) - 1,
                    facts=facts | {"draft": "no" if i == len(tags) - 1 else "yes"},
                )
                is not None
            )
        return made

    def on_job(self, ev: Event, k: int) -> int:
        employer, title = ev.attrs["employer"], ev.attrs["title"]
        folder = self.home(f"Documents/Work/{employer}")
        stubs = folder + "/Pay stubs" if folder.startswith("Documents/Work") else folder
        resume = self.home("Documents/Resume")
        months = max(1, (ev.end - ev.start).days // 30)
        made = 0
        items: list[tuple[str, str, str, DocType, str, float]] = [
            (resume, f"{self.owner.name} resume", "pdf", DocType.RESUME, "pii", -0.1),
            (folder, f"{employer} offer letter", "pdf", DocType.LETTER, "pii", -0.05),
            (folder, f"{employer} employment agreement", "pdf", DocType.CONTRACT, "pii", 0.0),
        ]
        if months > 6:
            items.append((folder, f"{title} performance review", "docx", DocType.MEMO, "pii", 0.5))
            items.append(
                (folder, f"{employer} quarterly update", "pptx", DocType.PRESENTATION, "none", 0.7)
            )
        for i in range(months):
            at = (i + 0.9) / months
            when = self.during(ev, at, at)
            items.append(
                (stubs, f"{when:%Y-%m} pay stub", "pdf", DocType.PAY_STUB, "financial", at)
            )
        for where, words, ext, dt, sens, at in items:
            if made >= k:
                break
            facts = {"period": words[:7]} if dt == DocType.PAY_STUB else {}
            when = self.during(ev, at, at)
            made += self.doc(ev, where, words, ext, dt, when, sens, facts=facts) is not None
        return made

    def on_tax_year(self, ev: Event, k: int) -> int:
        year = int(ev.attrs["year"])
        folder = self.home(f"Documents/Taxes/{year}")
        made = 0
        items: list[tuple[str, str, DocType]] = []
        for other in self.events:
            if other.start.year <= year <= other.end.year:
                if other.type == "job":
                    items.append((f"W-2 {other.attrs['employer']} {year}", "pdf", DocType.TAX_FORM))
                elif other.type == "freelance_client" and len(items) < 6:
                    items.append((f"1099-NEC {other.attrs['client']}", "pdf", DocType.TAX_FORM))
        items += [
            (f"{year} federal return", "pdf", DocType.TAX_FORM),
            (f"{year} state return", "pdf", DocType.TAX_FORM),
            (f"{year} tax organizer", "xlsx", DocType.BUDGET),
            (f"charity receipt {year}", "pdf", DocType.RECEIPT),
        ]
        for i, (words, ext, dt) in enumerate(items[:k]):
            at = i / max(1, len(items))
            made += (
                self.doc(ev, folder, words, ext, dt, self.during(ev, at, at), "financial")
                is not None
            )
        return made

    def on_move(self, ev: Event, k: int) -> int:
        to = ev.attrs["to"]
        folder = self.home(f"Documents/Housing/{to} apartment")
        items = [
            (f"{to} lease", "pdf", DocType.LEASE, "pii", 0.0),
            ("moving quote", "pdf", DocType.INVOICE, "financial", 0.1),
            ("renters insurance policy", "pdf", DocType.CONTRACT, "pii", 0.3),
            ("utility setup confirmation", "pdf", DocType.INVOICE, "financial", 0.6),
            ("moving inventory", "xlsx", DocType.DATASET, "none", 0.2),
        ]
        made = 0
        for words, ext, dt, sens, at in items[:k]:
            made += self.doc(ev, folder, words, ext, dt, self.during(ev, at, at), sens) is not None
        if k > made:
            pics = self.camera_folder(ev, f"Pictures/{ev.start.year}/New apartment")
            made += self.photos(ev, pics, min(k - made, 5), 0.8, 1.0)
        return made

    def on_purchase(self, ev: Event, k: int) -> int:
        item, store = ev.attrs["item"], ev.attrs["store"]
        year = ev.start.year
        items = [
            (
                self.home(f"Documents/Receipts/{year}"),
                f"{store} receipt {item}",
                DocType.RECEIPT,
                "financial",
            ),
            (self.home("Documents/Manuals"), f"{item} manual", DocType.SPECIFICATION, "none"),
            (self.home("Documents/Receipts/Warranties"), f"{item} warranty", DocType.FORM, "none"),
        ]
        made = 0
        for folder, words, dt, sens in items[:k]:
            made += self.doc(ev, folder, words, "pdf", dt, self.during(ev), sens) is not None
        return made

    def on_medical(self, ev: Event, k: int) -> int:
        visit, clinic = ev.attrs["visit"], ev.attrs["clinic"]
        folder = self.home(f"Documents/Medical/{ev.start.year}")
        items = [
            (f"{clinic} {visit} visit summary", DocType.MEDICAL_RECORD, 0.0),
            (f"{visit} results", DocType.MEDICAL_RECORD, 0.5),
            (f"{clinic} bill", DocType.INVOICE, 0.8),
            (f"insurance claim {visit}", DocType.FORM, 1.0),
        ]
        made = 0
        for words, dt, at in items[:k]:
            made += (
                self.doc(ev, folder, words, "pdf", dt, self.during(ev, at, at), "medical")
                is not None
            )
        return made

    # ------------------------------------------------------------- background --

    def account(self, kind: str) -> str:
        if kind == "bank":
            return self.names.bank()
        if kind == "card":
            return self.names.card()
        if kind == "utility":
            return self.names.utility(self.owner.home_city)
        return self.names.carrier()

    def finance(self, k: int) -> None:
        """Up to `k` monthly statements and bills, sampled over each account's life."""
        rng = self.rng
        first = min((e.start for e in self.events), default=self.now.date())
        months = [
            (y, m)
            for y in range(first.year, self.now.year + 1)
            for m in range(1, 13)
            if (y, m) >= (first.year, first.month)
        ]
        slots = []
        for kind, chance, dt, word, patterns in ACCOUNTS:
            if rng.random() >= chance:
                continue
            name = self.account(kind)
            opened = rng.randrange(len(months)) if kind != "bank" else 0
            day = rng.randint(1, 28)  # the statement closing day
            tidy = self.tidy()
            pattern = rng.choice(patterns)
            for y, m in months[opened:]:
                when = datetime(y, m, day, tzinfo=UTC) + timedelta(
                    days=rng.randint(1, 12), seconds=rng.randint(7 * 3_600, 23 * 3_600)
                )
                if when < self.now:
                    slots.append((name, dt, word, tidy, pattern, date(y, m, day), when))
        for name, dt, word, tidy, pattern, closing, when in sorted(
            rng.sample(slots, min(k, len(slots)))
        ):
            label = f"{dt.value}: {name} {closing:%Y-%m}"
            size = self.size("pdf", 0.4)
            facts = {"account": name, "closing": closing.isoformat()}
            if tidy:
                folder = f"Documents/Finance/{name}/{closing.year}"
                self.add_named(
                    folder,
                    f"{closing:%Y-%m} {word}",
                    "pdf",
                    when,
                    dt,
                    size=size,
                    sensitivity="financial",
                    description=label,
                    facts=facts,
                )
                continue
            stem = pattern.format(d=closing, n=rng.randint(10**8, 10**9 - 1))
            path = f"Downloads/{stem}.pdf"
            added = self.add(
                path, size, when, dt, sensitivity="financial", description=label, facts=facts
            )
            if added and rng.random() < REDOWNLOAD_RATE:
                self.duplicate(path)

    def background(self, k: int) -> None:
        self.ssh()
        self.dotfiles()
        rng = self.rng
        dev = self.persona.archetype == "developer"
        shares = {
            "downloads": 0.5,
            "finance": 0.1,
            "cache": 0.2,
            "desktop": 0.15,
            "logs": 0.1 if dev else 0.0,
        }
        areas = [a for a, w in shares.items() if w > 0]
        picks = rng.choices(areas, [shares[a] for a in areas], k=max(0, k))
        for area in areas:
            n = picks.count(area)
            if n:
                getattr(self, area)(n)


def _allocate(rng: random.Random, events: list[Event], budget: int) -> dict[str, int]:
    """Split `budget` files across events by type weight, respecting caps."""
    if not events or budget <= 0:
        return {}
    # Small budgets go to fewer events, so each one still looks like itself (a trip
    # with photos, not a lone boarding pass). Always keep at least one elastic event.
    want = max(1, budget // FILES_PER_EVENT)
    if want < len(events):
        elastic = [e for e in events if BUDGET[e.type][1] is None]
        keep = {rng.choice(elastic).id} if elastic else set()
        rest = [e for e in events if e.id not in keep]
        # Weighted sampling without replacement: sort by u ** (1 / weight).
        rest.sort(key=lambda e: rng.random() ** (1 / BUDGET[e.type][0]), reverse=True)
        keep |= {e.id for e in rest[: want - len(keep)]}
        events = [e for e in events if e.id in keep]
    weights = [BUDGET[e.type][0] for e in events]
    counts = dict.fromkeys((e.id for e in events), 0)
    for e in rng.choices(events, weights, k=budget):
        counts[e.id] += 1
    excess = 0
    for e in events:
        cap = BUDGET[e.type][1]
        if cap is not None and counts[e.id] > cap:
            excess += counts[e.id] - cap
            counts[e.id] = cap
    elastic = [e for e in events if BUDGET[e.type][1] is None]
    if excess and elastic:
        for e in rng.choices(elastic, [BUDGET[e.type][0] for e in elastic], k=excess):
            counts[e.id] += 1
    return counts


def _draw(seed: int, cfg: GenConfig, adjust: int) -> tuple[LifeBuilder, Persona]:
    wrng = random.Random(f"life-world:{seed}")
    wnames = NameBank(f"{seed}:world")
    persona, owner = make_persona(seed, wrng, wnames, cfg.world)
    now = sample_now(wrng, cfg.world)
    first = date(cfg.world.timeline_years[0], 1, 1)
    events = make_timeline(wrng, wnames, persona, owner, first, now)

    rng = random.Random(f"life-files:{seed}")
    b = LifeBuilder(rng, now, persona, owner, NameBank(f"{seed}:files"), events, cfg.tree.max_depth)
    lo, hi = cfg.tree.target_files
    target = rng.randint(lo, hi) + adjust
    background = round(target * BACKGROUND_SHARE)
    plan = _allocate(rng, events, max(0, target - background - 7))
    for ev in events:
        k = plan.get(ev.id, 0)
        if k > 0:
            getattr(b, f"on_{ev.type}")(ev, k)
    b.background(background)
    apply_noise(random.Random(f"life-noise:{seed}"), b, persona.tidiness, cfg.tree.noise)
    return b, persona


def life_tree(seed: int, cfg: GenConfig | None = None) -> TreeSpec:
    """A home folder grown from a persona's timeline. Same seed and config -> same spec."""
    cfg = cfg or PRESETS["full"]
    lo, hi = cfg.tree.target_files
    adjust = 0
    for _ in range(MAX_REDRAWS):
        b, persona = _draw(seed, cfg, adjust)
        n = len(b.files)
        if n > hi:
            adjust -= n - hi
        elif n < lo:
            adjust += lo - n
        else:
            files, dirs = b.files_and_dirs()
            return TreeSpec(
                seed=seed,
                generator_version=GENERATOR_VERSION,
                now=b.now,
                persona=persona,
                events=[e for e in b.events if e.id in b.used],
                dirs=dirs,
                files=files,
            )
    raise RuntimeError(f"life tree {seed}: can't fit {lo}..{hi} files")
