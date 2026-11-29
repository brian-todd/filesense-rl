"""Life-timeline events that files are emitted from."""

from __future__ import annotations

from datetime import date
from typing import Literal

from filesense_rl.schema.base import SpecModel

EventType = Literal[
    "trip",
    "tax_year",
    "job",
    "freelance_client",
    "project",
    "move",
    "hobby",
    "school_term",
    "purchase",
    "medical",
    "celebration",
]


class Event(SpecModel):
    id: str
    type: EventType
    start: date
    end: date
    attrs: dict[str, str]  # location, employer, client, course code ...
