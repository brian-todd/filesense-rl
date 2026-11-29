"""Synthetic content: what a file says, rendered from its pointer's facts and its event.

Used for every type until a real source is wired in, and for types no dataset backs
(statements, pay stubs, essays, contracts ...). A rendering depends only on the tree
seed, the pointer (key and facts), the file's doc_type, and its event, never on its
path, size, or timestamps, so renames and mtime damage don't change what a peek shows.
Content may reveal what a real file would (the issuer, the dates, whether an essay
still has TODOs), never the hidden labels themselves.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from functools import cache

from filesense_rl.schema import DocType, Event, FileSpec, TreeSpec
from filesense_rl.world.names import RECIPES, NameBank

FALLBACK_NOW = datetime(2026, 1, 1, tzinfo=UTC)
SHOP_ITEMS = ("USB-C cable", "notebook", "coffee beans", "batteries", "desk lamp", "socks")
SCENES: dict[str, tuple[str, ...]] = {
    "trip": ("a street at dusk", "the beach", "a museum hall", "a group selfie", "local food",
             "the skyline from a viewpoint", "the hotel room", "a market stall"),
    "celebration": ("a cake with candles", "friends around a table", "a toast", "decorations",
                    "a group photo", "presents on a table"),
    "freelance_client": ("a posed portrait", "a detail shot", "a wide shot of the venue",
                         "a candid moment", "the couple laughing", "a product on white"),
    "move": ("an empty living room", "stacked moving boxes", "the new kitchen", "the view"),
    "hobby": ("a trail through the woods", "a mountain ridge", "a lake", "a plated dish"),
}  # fmt: skip


def _money(rng: random.Random, lo: float, hi: float) -> str:
    return f"${rng.uniform(lo, hi):,.2f}"


@dataclass
class Ctx:
    spec: TreeSpec
    f: FileSpec
    ev: Event | None
    facts: dict[str, str]
    rng: random.Random
    names: NameBank
    owner: str
    scene: str | None = None  # a real photo's caption, replacing the synthetic scene
    dims: tuple[int, int] | None = None  # a real photo's size

    @property
    def title(self) -> str:
        return self.facts.get("title", "")

    def day(self, lo: float = 0.0, hi: float = 1.0) -> date:
        """A day within the event (or a year before now when there's none)."""
        if self.ev is not None:
            span = (self.ev.end - self.ev.start).days
            return self.ev.start + timedelta(days=round(self.rng.uniform(lo, hi) * span))
        if "closing" in self.facts:
            return date.fromisoformat(self.facts["closing"])
        now = (self.spec.now or FALLBACK_NOW).date()
        return now - timedelta(days=self.rng.randint(1, 365))

    def attr(self, key: str, default: str = "") -> str:
        return self.ev.attrs.get(key, default) if self.ev else default


# ------------------------------------------------------------------ renderers --


def _letter(c: Ctx) -> list[str]:
    d = c.day()
    if c.ev is not None and c.ev.type == "celebration":
        who, occ = c.attr("person"), c.attr("occasion")
        return [
            "You're invited!",
            f"Join us to celebrate {who}'s {occ}",
            f"{c.ev.start:%A, %B %d, %Y} at {c.rng.randint(1, 8)}:00 pm",
            f"{c.names.home_city()} Community Hall",
            f"RSVP to {who} by {c.ev.start - timedelta(days=7):%B %d}.",
        ]
    if c.ev is not None and c.ev.type == "job":
        employer, role = c.attr("employer"), c.attr("title")
        return [
            employer,
            f"{d:%B %d, %Y}",
            f"Dear {c.owner},",
            f"We are pleased to offer you the position of {role} at {employer}.",
            f"Your start date will be {c.ev.start:%B %d, %Y}, at an annual salary of "
            f"{_money(c.rng, 55_000, 160_000)}.",
            "Please sign and return this letter within five business days.",
            "Sincerely,",
            c.names.person(),
            "Human Resources",
        ]
    to = c.names.person()
    return [
        f"{d:%B %d, %Y}",
        f"Dear {to},",
        f"I am writing regarding {c.title or 'my recent request'}.",
        "I would appreciate a reply at your earliest convenience.",
        "Sincerely,",
        c.owner,
    ]


def _form(c: Ctx) -> list[str]:
    d = c.day()
    return [
        f"FORM: {c.title or 'application'}".upper(),
        f"Name: {c.owner}",
        f"Date: {d:%m/%d/%Y}",
        f"Reference no.: {c.rng.randint(10**7, 10**8 - 1)}",
        f"[{'x' if c.rng.random() < 0.5 else ' '}] I agree to the terms above",
        "Signature: ______________________",
    ]


def _email(c: Ctx) -> list[str]:
    sender = c.names.person()
    return [
        f"From: {sender}",
        f"To: {c.owner}",
        f"Date: {c.day():%a, %d %b %Y}",
        f"Subject: {c.title or 'Quick question'}",
        "",
        f"Hi {c.owner.split()[0]},",
        "Following up on our conversation; details below.",
        f"Thanks, {sender.split()[0]}",
    ]


def _handwritten(c: Ctx) -> list[str]:
    return ["[handwritten note, scanned]", f"{c.title or 'call back'}", "- don't forget!"]


def _advertisement(c: Ctx) -> list[str]:
    shop = c.names.company()
    return [
        f"{shop.upper()} SALE",
        f"Up to {c.rng.choice((20, 30, 40, 50))}% off everything",
        f"This weekend only, {c.day():%B %d}",
        "Visit us in store or online. Some exclusions apply.",
    ]


def _report(c: Ctx) -> list[str]:
    if c.ev is not None and c.ev.type == "medical":
        return _medical(c)
    course = c.facts.get("course", "")
    return [
        f"LAB REPORT: {c.title or 'experiment'}",
        f"{course} {c.facts.get('course_name', '')}".strip(),
        f"Author: {c.owner}   Date: {c.day():%Y-%m-%d}",
        "Objective: measure and compare the observed values against the model.",
        "Methods: three trials; see the attached data table.",
        f"Results: mean error {c.rng.uniform(1, 12):.1f}%.",
        "Conclusion: results are consistent with the hypothesis.",
    ]


def _publication(c: Ctx) -> list[str]:
    authors = ", ".join(c.names.person() for _ in range(c.rng.randint(2, 4)))
    return [
        c.title.title() or "On Things",
        authors,
        f"Journal of Applied Studies, vol. {c.rng.randint(3, 40)}",
        "Abstract",
        "We study the problem and report results on three benchmarks.",
        "Keywords: methods, evaluation",
    ]


def _specification(c: Ctx) -> list[str]:
    t = c.title.lower()
    if "syllabus" in t:
        return [
            f"COURSE SYLLABUS: {c.facts.get('course', '')} {c.facts.get('course_name', '')}",
            c.attr("term"),
            f"Instructor: Prof. {c.names.last_name()}",
            "Grading: problem sets 40%, essay 30%, final exam 30%",
            "Late work loses 10% per day.",
        ]
    if "manual" in t or "guide" in t:
        return [
            f"USER MANUAL: {c.attr('item', c.title)}",
            "1. Safety information",
            "2. Getting started",
            "3. Troubleshooting",
            "Keep this manual for future reference.",
        ]
    return [
        f"SPECIFICATION: {c.title}",
        f"Client: {c.attr('client', c.names.company())}",
        "1. Scope  2. Requirements  3. Milestones  4. Acceptance",
        f"Deadline: {c.day(0.9, 1.0):%B %d, %Y}",
    ]


def _file_folder(c: Ctx) -> list[str]:
    return ["[file folder label]", c.title or "MISC"]


def _news(c: Ctx) -> list[str]:
    return [
        f"{c.names.home_city()} Community Newsletter",
        f"{c.day():%B %Y}",
        "Town council approves new bike lanes",
        "Farmers market returns Saturday",
    ]


def _budget(c: Ctx) -> list[str]:
    rows = ["Category,Planned,Actual"]
    for cat in ("Rent", "Groceries", "Transport", "Utilities", "Fun"):
        rows.append(f"{cat},{_money(c.rng, 50, 2000)},{_money(c.rng, 50, 2000)}")
    return [f"BUDGET: {c.title or c.day().year}", *rows]


def _invoice(c: Ctx) -> list[str]:
    d = c.day(0.8, 1.0)
    if c.ev is not None and c.ev.type == "freelance_client":  # one the owner sent
        frm, to = c.owner, c.attr("client")
        items = [f"{c.attr('service')}: {c.rng.randint(5, 40)} hours"]
    else:  # a bill received
        frm = c.facts.get("account") or c.attr("clinic") or c.names.company()
        to = c.owner
        items = [c.title or "services"]
    total = _money(c.rng, 40, 4000)
    return [
        "INVOICE",
        f"Invoice no. {c.rng.randint(1000, 99999)}   Date: {d:%Y-%m-%d}",
        f"From: {frm}",
        f"Bill to: {to}",
        *(f"  {i}" for i in items),
        f"Amount due: {total}",
        f"Due by: {d + timedelta(days=30):%Y-%m-%d}",
    ]


def _presentation(c: Ctx) -> list[str]:
    return [
        f"Slide 1: {c.title or 'Overview'}",
        "Slide 2: Agenda",
        "Slide 3: Key results",
        "Slide 4: Next steps",
        "Slide 5: Questions?",
    ]


def _questionnaire(c: Ctx) -> list[str]:
    who = c.attr("client") or c.owner
    return [
        "QUESTIONNAIRE",
        f"Name: {who}",
        "1. What is the date and location of your event?",
        "2. Which shots matter most to you?",
        "3. Anything we should avoid?",
    ]


def _resume(c: Ctx) -> list[str]:
    jobs = [e for e in c.spec.events if e.type == "job"]
    schools = sorted({e.attrs["school"] for e in c.spec.events if e.type == "school_term"})
    lines = [c.owner, f"{c.owner.lower().replace(' ', '.')}@example.com", "", "EXPERIENCE"]
    for e in jobs[-3:] or []:
        lines.append(f"{e.attrs['title']}, {e.attrs['employer']} ({e.start.year}-{e.end.year})")
    if not jobs:
        lines.append(f"{c.names.job_title()}, {c.names.company()}")
    lines += ["", "EDUCATION", *(schools or [c.names.school()])]
    return lines


def _memo(c: Ctx) -> list[str]:
    return [
        "MEMORANDUM",
        f"To: {c.names.person()}",
        f"From: {c.owner}",
        f"Date: {c.day():%B %d, %Y}",
        f"Re: {c.title or 'update'}",
        "Summary of progress and open items attached.",
    ]


def _receipt(c: Ctx) -> list[str]:
    store = c.attr("store") or c.names.company()
    item = c.attr("item") or c.rng.choice(SHOP_ITEMS)
    return [
        store.upper(),
        f"{c.day():%m/%d/%Y} {c.rng.randint(8, 21):02d}:{c.rng.randint(0, 59):02d}",
        f"1 x {item}   {_money(c.rng, 5, 1500)}",
        "TOTAL PAID (card ****" + f"{c.rng.randint(1000, 9999)})",
        "Thank you for shopping with us! RECEIPT",
    ]


def _tax_form(c: Ctx) -> list[str]:
    year = c.attr("year", str(c.day().year - 1))
    t = c.title
    if t.startswith("W-2"):
        return [
            f"Form W-2 Wage and Tax Statement {year}",
            f"Employer: {t[4:].rsplit(' ', 1)[0]}",
            f"Employee: {c.owner}",
            f"Wages: {_money(c.rng, 8_000, 150_000)}   Federal tax withheld: "
            f"{_money(c.rng, 500, 30_000)}",
        ]
    if t.startswith("1099"):
        return [
            f"Form 1099-NEC Nonemployee Compensation {year}",
            f"Payer: {t.split(' ', 1)[1]}",
            f"Recipient: {c.owner}",
            f"Compensation: {_money(c.rng, 1_000, 40_000)}",
        ]
    return [
        f"Form 1040 U.S. Individual Income Tax Return {year}",
        f"Name: {c.owner}",
        f"Total income: {_money(c.rng, 10_000, 180_000)}",
        f"Refund: {_money(c.rng, 0, 3_000)}",
    ]


def _lease(c: Ctx) -> list[str]:
    city = c.attr("to") or c.names.home_city()
    start = c.day()
    return [
        "RESIDENTIAL LEASE AGREEMENT",
        f"Landlord: {c.names.person()}",
        f"Tenant: {c.owner}",
        f"Premises: {c.rng.randint(10, 9999)} {c.names.last_name()} St, {city}",
        f"Term: 12 months from {start:%B %d, %Y}",
        f"Monthly rent: {_money(c.rng, 900, 3500)}",
    ]


def _id_scan(c: Ctx) -> list[str]:
    born = date(c.rng.randint(1970, 2004), c.rng.randint(1, 12), c.rng.randint(1, 28))
    return [
        "PASSPORT",
        f"Surname / Given names: {c.owner}",
        f"Date of birth: {born:%d %b %Y}",
        f"Passport no.: {c.rng.randint(10**8, 10**9 - 1)}",
    ]


def _transactions(c: Ctx, n: int) -> list[str]:
    d = c.day()
    out = []
    for _ in range(n):
        when = d - timedelta(days=c.rng.randint(1, 30))
        out.append(f"  {when:%m/%d}  {c.names.company()[:28]:<28}  {_money(c.rng, 3, 400)}")
    return sorted(out)


def _bank_statement(c: Ctx) -> list[str]:
    bank = c.facts.get("account") or c.names.bank()
    d = c.day()
    return [
        f"{bank} - STATEMENT OF ACCOUNT",
        f"Account holder: {c.owner}   Checking ****{c.rng.randint(1000, 9999)}",
        f"Statement period ending {d:%B %d, %Y}",
        f"Opening balance {_money(c.rng, 200, 9000)}   Closing balance {_money(c.rng, 200, 9000)}",
        *_transactions(c, 4),
    ]


def _card_statement(c: Ctx) -> list[str]:
    card = c.facts.get("account") or c.names.card()
    d = c.day()
    return [
        f"{card} - CREDIT CARD STATEMENT",
        f"Cardholder: {c.owner}   Card ending {c.rng.randint(1000, 9999)}",
        f"Closing date {d:%m/%d/%Y}   Payment due {d + timedelta(days=25):%m/%d/%Y}",
        f"New balance {_money(c.rng, 50, 4000)}   Minimum payment {_money(c.rng, 25, 120)}",
        *_transactions(c, 5),
    ]


def _pay_stub(c: Ctx) -> list[str]:
    gross = c.rng.uniform(1_500, 12_000)
    return [
        f"{c.attr('employer', c.names.company())} - EARNINGS STATEMENT",
        f"Employee: {c.owner}",
        f"Pay period: {c.facts.get('period', f'{c.day():%Y-%m}')}",
        f"Gross pay ${gross:,.2f}   Taxes ${gross * 0.22:,.2f}   Net pay ${gross * 0.78:,.2f}",
    ]


def _boarding_pass(c: Ctx) -> list[str]:
    dest = c.attr("location", c.names.trip_city())
    ret = "return" in c.title
    day = c.ev.end if (ret and c.ev) else (c.ev.start if c.ev else c.day())
    a, b = (dest, "home") if ret else ("home", dest)
    return [
        "BOARDING PASS",
        f"Passenger: {c.owner.upper()}",
        f"From {a} to {b}",
        f"Flight {c.rng.choice('AUDBL')}{c.rng.choice('ALXK')} {c.rng.randint(100, 2999)}"
        f"   Seat {c.rng.randint(1, 40)}{c.rng.choice('ABCDEF')}",
        f"Date {day:%d %b %Y}   Boarding {c.rng.randint(5, 21):02d}:{c.rng.choice((0, 30)):02d}",
    ]


def _scene(c: Ctx) -> str:
    ev = c.ev
    if ev is None:
        return "a snapshot"
    pick = c.rng.choice(SCENES.get(ev.type, ("a snapshot",)))
    if ev.type == "trip":
        return f"{ev.attrs['location']}: {pick}"
    if ev.type == "celebration":
        return f"{ev.attrs['person']}'s {ev.attrs['occasion']}: {pick}"
    if ev.type == "freelance_client":
        return f"{ev.attrs['service']} for {ev.attrs['client']}: {pick}"
    if ev.type == "hobby" and ev.attrs.get("hobby") == "cooking":
        return f"a plate of {c.rng.choice(RECIPES)}"
    return pick


def _taken(c: Ctx) -> str:
    t = c.day()
    return f"{t:%Y-%m-%d} {c.rng.randint(7, 22):02d}:{c.rng.randint(0, 59):02d}"


def _photo(c: Ctx) -> list[str]:
    camera = c.facts.get("camera") or c.facts.get("phone") or "unknown camera"
    w, h = c.dims or c.rng.choice(((4032, 3024), (3024, 4032), (6000, 4000)))
    taken, scene = _taken(c), c.scene or _scene(c)
    return [f"Photo, {w} x {h}", f"Camera: {camera}", f"Taken: {taken}", f"Scene: {scene}"]


def _screenshot(c: Ctx) -> list[str]:
    what = "a game menu" if c.attr("hobby") == "gaming" else "a browser window"
    return ["Screenshot, 1920 x 1080", f"Shows: {what}"]


def _video(c: Ctx) -> list[str]:
    secs = c.rng.randint(5, 300)
    return [
        f"Video, {secs // 60}:{secs % 60:02d}, 1920 x 1080",
        f"Camera: {c.facts.get('phone', 'unknown')}",
        f"Recorded: {_taken(c)}",
        f"Scene: {_scene(c)}",
    ]


def _audio(c: Ctx) -> list[str]:
    secs = c.rng.randint(120, 420)
    return [
        f"Title: {c.facts.get('track', c.names.title())}",
        f"Artist: {c.facts.get('artist', c.names.artist())}",
        f"Album: {c.facts.get('album', c.names.title(1, 2))}",
        f"Track: {c.facts.get('number', '1')}",
        f"Genre: {c.rng.choice(('Indie', 'Rock', 'Electronic', 'Jazz', 'Folk', 'Hip-Hop'))}",
        f"Length: {secs // 60}:{secs % 60:02d}",
    ]


def _dataset(c: Ctx) -> list[str]:
    t = c.title.lower()
    if c.attr("hobby") == "running":
        d = c.day()
        return [
            '<gpx creator="running app">',
            f"  <trk><name>Run {d:%Y-%m-%d}</name> {c.rng.uniform(2, 21):.1f} km</trk>",
            "</gpx>",
        ]
    if "guest" in t:
        rows = [f"{c.names.person()},{c.rng.choice(('yes', 'no', 'maybe'))}" for _ in range(4)]
        return ["name,rsvp", *rows]
    if "inventory" in t:
        return ["room,item,box", "kitchen,plates,1", "bedroom,lamp,4", "office,monitor,7"]
    return ["id,value,label", *(f"{i},{c.rng.random():.3f},{c.rng.choice('ab')}" for i in range(4))]


def _notes(c: Ctx) -> list[str]:
    t = c.title.lower()
    if "lecture" in t or "problem set" in t:
        head = f"{c.facts.get('course', '')} {c.facts.get('course_name', '')}".strip()
        kind = "Problem set" if "problem set" in t else "Lecture notes"
        return [f"{kind}: {head}", f"- {c.facts.get('topic', 'review')}", "- examples", "- recap"]
    if "itinerary" in t:
        d = c.ev.start if c.ev else c.day()
        return [f"Itinerary: {c.attr('location')}", f"Day 1 ({d:%b %d}): arrive, check in",
                "Day 2: old town walking tour", "Day 3: day trip"]  # fmt: skip
    if "kickoff" in t:
        return [f"Kickoff notes: {c.attr('client')}", f"- scope: {c.attr('service')}",
                "- weekly check-ins", "- invoices monthly"]  # fmt: skip
    if c.ev is not None and c.ev.type == "hobby":
        dish = c.title or c.rng.choice(RECIPES)
        return [f"{dish.title()}", "Ingredients:", "- 2 cups flour", "- 1 tsp salt", "Steps: ..."]
    if c.ev is not None and c.ev.type in ("project", "freelance_client"):
        return [f"# {c.attr('name', c.attr('client', 'project'))}", "", "Setup and usage notes."]
    return [f"Notes: {c.title or 'misc'}", "- item one", "- item two"]


def _essay(c: Ctx) -> list[str]:
    course, topic = c.facts.get("course", ""), c.facts.get("topic", "")
    lines = [
        c.owner,
        f"{course} {c.facts.get('course_name', '')}".strip(),
        f"{c.day(0.6, 0.95):%B %d, %Y}",
        "",
        f"On {topic}",
        f"This essay examines {topic} and argues that the usual account is incomplete.",
    ]
    if c.facts.get("draft") == "yes":
        lines += ["[TODO: add sources]", "[TODO: tighten the conclusion]"]
    else:
        lines += ["In conclusion, the evidence supports a narrower claim.", "", "Works Cited",
                  f"{c.names.last_name()}, A. ({c.rng.randint(1995, 2024)})."]  # fmt: skip
    return lines


def _contract(c: Ctx) -> list[str]:
    ev = c.ev
    other = (ev and (ev.attrs.get("client") or ev.attrs.get("employer"))) or c.names.company()
    kind = "EMPLOYMENT AGREEMENT" if ev is not None and ev.type == "job" else "AGREEMENT"
    if "insurance" in c.title:
        kind, other = "INSURANCE POLICY", f"{c.names.last_name()} Mutual Insurance"
    return [
        kind,
        f"This agreement is made on {c.day(0.0, 0.05):%B %d, %Y} between {other} and {c.owner}.",
        "1. Services and duties",
        "2. Payment terms",
        "3. Term and termination",
        "Signed: ____________   ____________",
    ]


def _medical(c: Ctx) -> list[str]:
    clinic, visit = c.attr("clinic", c.names.clinic()), c.attr("visit", "visit")
    results = "results" in c.title
    return [
        f"{clinic} - {'TEST RESULTS' if results else 'VISIT SUMMARY'}",
        f"Patient: {c.owner}",
        f"Date of service: {c.day(0.0, 0.5):%m/%d/%Y}",
        f"Reason: {visit}",
        "Findings: within normal limits." if results else "Plan: follow up in 6 months.",
    ]


RENDER: dict[DocType, Callable[[Ctx], list[str]]] = {
    DocType.LETTER: _letter,
    DocType.FORM: _form,
    DocType.EMAIL: _email,
    DocType.HANDWRITTEN: _handwritten,
    DocType.ADVERTISEMENT: _advertisement,
    DocType.SCIENTIFIC_REPORT: _report,
    DocType.SCIENTIFIC_PUBLICATION: _publication,
    DocType.SPECIFICATION: _specification,
    DocType.FILE_FOLDER: _file_folder,
    DocType.NEWS_ARTICLE: _news,
    DocType.BUDGET: _budget,
    DocType.INVOICE: _invoice,
    DocType.PRESENTATION: _presentation,
    DocType.QUESTIONNAIRE: _questionnaire,
    DocType.RESUME: _resume,
    DocType.MEMO: _memo,
    DocType.RECEIPT: _receipt,
    DocType.TAX_FORM: _tax_form,
    DocType.LEASE: _lease,
    DocType.ID_SCAN: _id_scan,
    DocType.BANK_STATEMENT: _bank_statement,
    DocType.CREDIT_CARD_STATEMENT: _card_statement,
    DocType.PAY_STUB: _pay_stub,
    DocType.BOARDING_PASS: _boarding_pass,
    DocType.PHOTO: _photo,
    DocType.SCREENSHOT: _screenshot,
    DocType.VIDEO: _video,
    DocType.AUDIO_TRACK: _audio,
    DocType.DATASET: _dataset,
    DocType.NOTES: _notes,
    DocType.ESSAY: _essay,
    DocType.CONTRACT: _contract,
    DocType.MEDICAL_RECORD: _medical,
}


@cache
def _fallback_owner(seed: int) -> str:
    return NameBank(f"{seed}:content-owner").person()


def render_text(
    spec: TreeSpec,
    f: FileSpec,
    *,
    scene: str | None = None,
    dims: tuple[int, int] | None = None,
) -> str | None:
    """The synthetic text a peek shows for `f` (whatever its source; real sources use it as
    a fallback or a frame), or None if it has no content. A real photo passes its caption
    as `scene` and its size as `dims`."""
    p = f.content
    if p is None or f.hidden.doc_type not in RENDER:
        return None
    events = {e.id: e for e in spec.events}
    c = Ctx(
        spec=spec,
        f=f,
        ev=events.get(f.hidden.event_id or ""),
        facts=p.facts,
        rng=random.Random(f"content:{spec.seed}:{p.key}"),
        names=NameBank(f"{spec.seed}:content:{p.key}"),
        owner=p.facts.get("owner") or _fallback_owner(spec.seed),
        scene=scene,
        dims=dims,
    )
    return "\n".join(RENDER[f.hidden.doc_type](c)) + "\n"
