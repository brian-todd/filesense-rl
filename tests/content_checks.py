"""What peeked content must say for each type, and words it must never contain."""

import re

from filesense_rl.schema import DocType

# What each type's synthetic content must say, so a peek tells the types apart.
TELLTALE: dict[DocType, str] = {
    DocType.LETTER: r"Dear |invited|Sincerely",
    DocType.FORM: r"^FORM: ",
    DocType.EMAIL: r"^From: .*\nTo: ",
    DocType.HANDWRITTEN: r"handwritten",
    DocType.ADVERTISEMENT: r"SALE",
    DocType.SCIENTIFIC_REPORT: r"LAB REPORT|TEST RESULTS",
    DocType.SCIENTIFIC_PUBLICATION: r"^Abstract$",
    DocType.SPECIFICATION: r"SYLLABUS|MANUAL|SPECIFICATION",
    DocType.FILE_FOLDER: r"file folder",
    DocType.NEWS_ARTICLE: r"Newsletter",
    DocType.BUDGET: r"^BUDGET",
    DocType.INVOICE: r"^INVOICE$",
    DocType.PRESENTATION: r"^Slide 1: ",
    DocType.QUESTIONNAIRE: r"^QUESTIONNAIRE$",
    DocType.RESUME: r"^EXPERIENCE$",
    DocType.MEMO: r"^MEMORANDUM$",
    DocType.RECEIPT: r"RECEIPT",
    DocType.TAX_FORM: r"^Form (W-2|1099-NEC|1040) ",
    DocType.LEASE: r"LEASE AGREEMENT",
    DocType.ID_SCAN: r"^PASSPORT$",
    DocType.BANK_STATEMENT: r"STATEMENT OF ACCOUNT",
    DocType.CREDIT_CARD_STATEMENT: r"CREDIT CARD STATEMENT",
    DocType.PAY_STUB: r"EARNINGS STATEMENT",
    DocType.BOARDING_PASS: r"^BOARDING PASS$",
    DocType.PHOTO: r"^Photo, \d+ x \d+",
    DocType.SCREENSHOT: r"^Screenshot, ",
    DocType.VIDEO: r"^Video, ",
    DocType.AUDIO_TRACK: r"^Title: .*\nArtist: ",
    DocType.DATASET: r"<gpx|^[a-z]+,[a-z]+",
    DocType.NOTES: r"(?i)notes|itinerary|problem set|ingredients|^# ",
    DocType.ESSAY: r"This essay examines",
    DocType.CONTRACT: r"AGREEMENT|INSURANCE POLICY",
    DocType.MEDICAL_RECORD: r"VISIT SUMMARY|TEST RESULTS",
}
LEAKS = re.compile(r"\bev\d{3}\b|deletable|protected|duplicate|is_final|bundle", re.IGNORECASE)
