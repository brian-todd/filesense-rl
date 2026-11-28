"""Timelines from templates: the events of a persona's life that files come from.

Each archetype has its own mix (a student has terms and summer jobs; a developer has jobs,
side projects, and clients; a photographer has a stream of client shoots). Events get
dates inside the configured years, clipped to the tree's present, and details (`attrs`)
from the NameBank. Ids are assigned in date order: ev000, ev001, ...
"""

from __future__ import annotations

import random
from datetime import date, datetime, timedelta

from filesense_rl.schema import Event, Persona
from filesense_rl.world.names import (
    DEV_SERVICES,
    HOBBIES,
    ITEMS,
    LANGUAGES,
    MEDICAL,
    OCCASIONS,
    PHOTO_SERVICES,
    TRIP_PURPOSES,
    NameBank,
)
from filesense_rl.world.persona import Owner

Draft = tuple[str, date, date, dict[str, str]]


class _Planner:
    def __init__(
        self, rng: random.Random, names: NameBank, owner: Owner, first: date, now: datetime
    ) -> None:
        self.rng = rng
        self.names = names
        self.owner = owner
        self.first = first
        self.today = now.date()
        self.years = range(first.year, self.today.year + 1)
        self.drafts: list[Draft] = []

    def day(self, lo: date, hi: date) -> date:
        span = max(0, (hi - lo).days)
        return lo + timedelta(days=self.rng.randint(0, span))

    def add(self, kind: str, start: date, end: date, **attrs: str) -> None:
        if start > self.today or end < self.first:
            return
        start, end = max(start, self.first), min(max(end, start), self.today)
        self.drafts.append((kind, start, end, attrs))

    def in_year(self, year: int, days: int) -> tuple[date, date]:
        start = self.day(date(year, 1, 1), date(year, 12, 31))
        return start, start + timedelta(days=days)

    # Shared across archetypes.
    def everyday(self, archetype: str) -> None:
        rng = self.rng
        for y in self.years:
            for _ in range(rng.randint(1, 2)):
                s, e = self.in_year(y, rng.randint(2, 10))
                purpose = rng.choice(TRIP_PURPOSES)
                if archetype != "developer" and purpose == "conference":
                    purpose = "vacation"
                self.add("trip", s, e, location=self.names.trip_city(), purpose=purpose)
            for _ in range(rng.randint(1, 2)):
                s, e = self.in_year(y, rng.randint(0, 3))
                self.add("purchase", s, e, item=rng.choice(ITEMS), store=self.names.company())
            if rng.random() < 0.6:
                s, e = self.in_year(y, rng.randint(0, 30))
                self.add("medical", s, e, visit=rng.choice(MEDICAL), clinic=self.names.clinic())
            if rng.random() < 0.7:
                s, e = self.in_year(y, rng.randint(0, 2))
                who = self.names.first_name()
                self.add("celebration", s, e, occasion=rng.choice(OCCASIONS), person=who)
        moves = rng.choice((0, 1, 1, 2))
        city = self.owner.home_city
        for _ in range(moves):
            s = self.day(self.first, self.today)
            new = self.names.home_city()
            self.add("move", s, s + timedelta(days=rng.randint(10, 40)), origin=city, to=new)
            city = new
        hobby = rng.choice(HOBBIES.get(archetype, ("music",)))
        self.add("hobby", self.first, self.today, hobby=hobby)

    def taxes(self, years: list[int]) -> None:
        for y in sorted(set(years)):
            filed = self.day(date(y + 1, 2, 1), date(y + 1, 4, 15))
            self.add("tax_year", date(y + 1, 1, 15), filed, year=str(y))

    # Archetypes.
    def student(self) -> None:
        rng = self.rng
        school = self.names.school()
        for y in self.years:
            for term, lo, hi in (("Spring", (1, 15), (5, 10)), ("Fall", (9, 1), (12, 15))):
                courses = [self.names.course() for _ in range(rng.randint(2, 4))]
                seen: dict[str, tuple[str, str, str]] = {c[0]: c for c in courses}
                self.add(
                    "school_term",
                    date(y, *lo),
                    date(y, *hi),
                    term=f"{term} {y}",
                    school=school,
                    courses="; ".join(f"{c} | {n} | {t}" for c, n, t in seen.values()),
                )
        worked = []
        for y in self.years:
            if rng.random() < 0.6:
                s = date(y, 6, rng.randint(1, 15))
                self.add(
                    "job",
                    s,
                    date(y, 8, rng.randint(10, 25)),
                    employer=self.names.company(),
                    title=rng.choice(("intern", "summer analyst", "research assistant")),
                )
                worked.append(y)
        self.taxes(worked)
        self.everyday("student")

    def developer(self) -> None:
        rng = self.rng
        cuts = sorted(self.day(self.first, self.today) for _ in range(rng.randint(0, 2)))
        starts = [self.first, *cuts]
        ends = [*cuts, self.today]
        for s, e in zip(starts, ends, strict=True):
            self.add("job", s, e, employer=self.names.company(), title=self.names.job_title())
        for y in self.years:
            if rng.random() < 0.8:
                s, e = self.in_year(y, rng.randint(30, 240))
                lang = rng.choice(LANGUAGES)
                self.add("project", s, e, name=self.names.project(), language=lang)
        for _ in range(rng.randint(0, 3)):
            s = self.day(self.first, self.today)
            client, service = self.names.company(), rng.choice(DEV_SERVICES)
            self.add(
                "freelance_client",
                s,
                s + timedelta(days=rng.randint(30, 120)),
                client=client,
                service=service,
            )
        self.taxes(list(self.years))
        self.everyday("developer")

    def photographer(self) -> None:
        rng = self.rng
        for y in self.years:
            for _ in range(rng.randint(3, 8)):
                s, e = self.in_year(y, rng.randint(14, 40))
                service = rng.choice(PHOTO_SERVICES)
                company = service in ("product shoot", "event", "real estate")
                client = self.names.company() if company else self.names.last_name()
                self.add("freelance_client", s, e, client=client, service=service)
        if rng.random() < 0.5:
            s, e = self.in_year(rng.choice(self.years), rng.randint(20, 90))
            self.add("project", s, e, name="portfolio-site", language="javascript")
        self.taxes(list(self.years))
        self.everyday("photographer")


def make_timeline(
    rng: random.Random,
    names: NameBank,
    persona: Persona,
    owner: Owner,
    first: date,
    now: datetime,
) -> list[Event]:
    """Events between `first` and `now`, sorted by date, with ids in that order."""
    p = _Planner(rng, names, owner, first, now)
    build = {"student": p.student, "developer": p.developer, "photographer": p.photographer}
    if persona.archetype not in build:
        raise ValueError(f"no timeline template for archetype {persona.archetype!r} yet")
    build[persona.archetype]()
    drafts = sorted(p.drafts, key=lambda d: (d[1], d[0], sorted(d[3].items())))
    return [
        Event.model_validate(
            {"id": f"ev{i:03d}", "type": kind, "start": s, "end": e, "attrs": attrs}
        )
        for i, (kind, s, e, attrs) in enumerate(drafts)
    ]
