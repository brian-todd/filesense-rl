"""NameBank: the surface text that fills names (people, places, courses, projects ...).

Everything here is flavor. Structure and labels come from the timeline and emitters, so
a NameBank can be swapped (say, for one grown offline by a small model) without touching
ground truth. This one combines Faker (fixed seed) with curated lists.

Faker's output can change between versions; uv.lock pins it, and the life generator's
pinned hash test catches an upgrade that changes names.
"""

from __future__ import annotations

import random
import re
import unicodedata
from functools import cache

from faker import Faker

# (code, course name, essay topics)
SUBJECTS: list[tuple[str, str, tuple[str, ...]]] = [
    ("BIO", "Cell Biology", ("mitochondrial disease", "CRISPR ethics", "cell signaling")),
    ("CHEM", "Organic Chemistry", ("green solvents", "chirality in drugs", "polymer recycling")),
    ("HIST", "Modern Europe", ("the Congress of Vienna", "Weimar inflation", "the Marshall Plan")),
    ("ECON", "Microeconomics", ("minimum wage effects", "rent control", "congestion pricing")),
    ("CS", "Data Structures", ("hash table design", "garbage collection", "B-trees")),
    ("MATH", "Linear Algebra", ("eigenfaces", "Markov chains", "least squares")),
    ("PSYC", "Intro Psychology", ("sleep and memory", "the bystander effect", "habit loops")),
    ("ENG", "American Literature", ("Gatsby's green light", "Morrison's Beloved", "Moby-Dick")),
    ("PHIL", "Ethics", ("the trolley problem", "effective altruism", "moral luck")),
    ("STAT", "Probability", ("the birthday problem", "Bayesian updating", "Monte Carlo")),
    ("SOC", "Urban Sociology", ("gentrification", "transit deserts", "third places")),
    ("ARTH", "Art History", ("Vermeer's light", "the Bauhaus", "Impressionist color")),
    ("PHYS", "Mechanics", ("projectile drag", "orbital transfers", "coupled pendulums")),
    ("POLS", "Comparative Politics", ("ranked-choice voting", "federalism", "coalition cabinets")),
    ("ENVS", "Climate Science", ("coral reef bleaching", "carbon pricing", "urban heat islands")),
    ("LING", "Syntax", ("code-switching", "island constraints", "creole grammar")),
]
WORLD_CITIES = (
    "Lisbon",
    "Tokyo",
    "Mexico City",
    "Reykjavik",
    "Barcelona",
    "Montreal",
    "Seoul",
    "Cape Town",
    "Buenos Aires",
    "Prague",
    "Kyoto",
    "Edinburgh",
    "Hanoi",
    "Marrakesh",
    "Vancouver",
    "Istanbul",
    "Copenhagen",
    "Lima",
    "Sydney",
    "Vienna",
    "Oaxaca",
    "Porto",
    "New Orleans",
    "Chicago",
    "Denver",
    "Austin",
    "Seattle",
    "Boston",
    "Yosemite",
    "Maui",
)
TRIP_PURPOSES = ("vacation", "vacation", "family visit", "wedding", "conference", "road trip")
PROJECT_HEADS = (
    "budget",
    "recipe",
    "photo",
    "weather",
    "chess",
    "habit",
    "market",
    "note",
    "trail",
    "garden",
    "invoice",
    "quiz",
    "music",
    "sleep",
    "plant",
    "bus",
    "pantry",
    "lyrics",
)
PROJECT_TAILS = ("tracker", "api", "bot", "sorter", "app", "cli", "dashboard", "scraper", "sync")
LANGUAGES = ("python", "python", "javascript", "go", "rust")
DEV_SERVICES = ("website redesign", "API integration", "data pipeline", "mobile app", "dashboard")
PHOTO_SERVICES = (
    "wedding",
    "engagement",
    "headshots",
    "family portraits",
    "product shoot",
    "event",
    "maternity",
    "real estate",
)
HOBBIES = {
    "student": ("music", "music", "cooking", "gaming", "running"),
    "developer": ("music", "gaming", "cooking", "running", "music"),
    "photographer": ("music", "cooking", "running", "hiking"),
}
ITEMS = (
    "laptop",
    "standing desk",
    "espresso machine",
    "bike",
    "headphones",
    "monitor",
    "camera lens",
    "tripod",
    "phone",
    "vacuum",
    "air purifier",
    "drone",
    "sofa",
    "mattress",
    "keyboard",
    "printer",
    "running shoes",
    "tent",
)
OCCASIONS = (
    "birthday",
    "wedding",
    "graduation",
    "baby shower",
    "anniversary",
    "housewarming",
    "retirement party",
    "reunion",
)
MEDICAL = (
    "annual physical",
    "dental cleaning",
    "eye exam",
    "physical therapy",
    "dermatology",
    "allergy test",
    "flu shot",
    "knee MRI",
)
CLINICS = ("Family Medicine", "Dental", "Clinic", "Health", "Eye Care", "Orthopedics")
CARD_PRODUCTS = ("Rewards Card", "Cash Back Card", "Travel Card", "Platinum Card")
UTILITIES = ("Power", "Electric", "Water", "Gas & Electric", "Energy")
CARRIERS = ("Wireless", "Mobile", "Telecom", "Broadband")
MUSIC_WORDS = (
    "Night",
    "River",
    "Paper",
    "Echo",
    "Gold",
    "Static",
    "Home",
    "Lights",
    "Summer",
    "Glass",
    "Hollow",
    "Neon",
    "Satellite",
    "Harbor",
    "Velvet",
    "Ghost",
    "Wild",
    "Silver",
    "Bloom",
    "Signal",
    "Northern",
    "Tide",
    "Ember",
    "Canyon",
    "Dream",
    "Motel",
    "Daylight",
    "Fever",
)
GENRES_PREFIX = ("The", "The", "", "")
RECIPES = (
    "banana bread",
    "chili",
    "pad thai",
    "sourdough",
    "lentil soup",
    "tacos",
    "ramen",
    "pesto pasta",
    "shakshuka",
    "curry",
    "granola",
    "pancakes",
    "dumplings",
    "risotto",
)


def clean(text: str) -> str:
    """Make text safe inside a single path component: NFC, no slashes or control chars,
    single spaces, no leading/trailing dots or spaces."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("/", "-").replace("\\", "-")
    text = re.sub(r"\s+", " ", text)
    text = "".join(ch for ch in text if unicodedata.category(ch)[0] != "C").strip(" .")
    return text or "untitled"


@cache
def _faker() -> Faker:
    return Faker("en_US")


class NameBank:
    """Seeded source of names for one tree. Not thread-safe (it reseeds a shared Faker)."""

    def __init__(self, seed: str) -> None:
        self.rng = random.Random(f"names:{seed}")
        self._seed = seed
        self._calls = 0

    def _fake(self) -> Faker:
        # Reseed per call, so each name depends only on (seed, call index) and nothing
        # else that shares the Faker instance can disturb the sequence.
        f = _faker()
        f.seed_instance(f"{self._seed}:{self._calls}")
        self._calls += 1
        return f

    # People and organizations.
    def person(self) -> str:
        return clean(self._fake().name())

    def first_name(self) -> str:
        return clean(self._fake().first_name())

    def last_name(self) -> str:
        return clean(self._fake().last_name())

    def company(self) -> str:
        return clean(self._fake().company())

    def job_title(self) -> str:
        return clean(self._fake().job())

    def school(self) -> str:
        f = self._fake()
        name = f.last_name() if self.rng.random() < 0.5 else f.city()
        return clean(f"{name} {self.rng.choice(('University', 'College', 'State University'))}")

    def clinic(self) -> str:
        return clean(f"{self._fake().last_name()} {self.rng.choice(CLINICS)}")

    # Accounts that send monthly paperwork.
    def bank(self) -> str:
        f = self._fake()
        r = self.rng.random()
        if r < 1 / 3:
            return clean(f"First {f.city()} Bank")
        if r < 2 / 3:
            return clean(f"{f.last_name()} Savings Bank")
        return clean(f"{f.city()} Credit Union")

    def card(self) -> str:
        return clean(f"{self._fake().last_name()} {self.rng.choice(CARD_PRODUCTS)}")

    def utility(self, city: str) -> str:
        return clean(f"{city} {self.rng.choice(UTILITIES)}")

    def carrier(self) -> str:
        return clean(f"{self._fake().last_name()} {self.rng.choice(CARRIERS)}")

    # Places.
    def home_city(self) -> str:
        return clean(self._fake().city())

    def trip_city(self) -> str:
        return self.rng.choice(WORLD_CITIES)

    # Things.
    def course(self) -> tuple[str, str, str]:
        """(code like "BIO 214", course name, an essay topic for it)."""
        code, name, topics = self.rng.choice(SUBJECTS)
        level = self.rng.choice((1, 2, 3, 4)) * 100 + self.rng.randint(1, 60)
        return f"{code} {level}", name, self.rng.choice(topics)

    def project(self) -> str:
        return f"{self.rng.choice(PROJECT_HEADS)}-{self.rng.choice(PROJECT_TAILS)}"

    def artist(self) -> str:
        if self.rng.random() < 0.4:
            return self.person()
        prefix = self.rng.choice(GENRES_PREFIX)
        words = " ".join(self.rng.sample(MUSIC_WORDS, 2))
        return f"{prefix} {words}".strip()

    def title(self, lo: int = 1, hi: int = 3) -> str:
        return " ".join(self.rng.sample(MUSIC_WORDS, self.rng.randint(lo, hi)))
