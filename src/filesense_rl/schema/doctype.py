"""DocType taxonomy (v1). Frozen at the end of Phase 4: answer keys depend on it, so
adding, removing, or renaming a type is a schema change (tests/test_schema.py pins it)."""

from __future__ import annotations

from enum import StrEnum


class DocType(StrEnum):
    # The 16 RVL-CDIP classes.
    LETTER = "letter"
    FORM = "form"
    EMAIL = "email"
    HANDWRITTEN = "handwritten"
    ADVERTISEMENT = "advertisement"
    SCIENTIFIC_REPORT = "scientific_report"
    SCIENTIFIC_PUBLICATION = "scientific_publication"
    SPECIFICATION = "specification"
    FILE_FOLDER = "file_folder"
    NEWS_ARTICLE = "news_article"
    BUDGET = "budget"
    INVOICE = "invoice"
    PRESENTATION = "presentation"
    QUESTIONNAIRE = "questionnaire"
    RESUME = "resume"
    MEMO = "memo"
    # FileSense additions.
    RECEIPT = "receipt"
    TAX_FORM = "tax_form"
    LEASE = "lease"
    ID_SCAN = "id_scan"
    BANK_STATEMENT = "bank_statement"
    PAY_STUB = "pay_stub"
    BOARDING_PASS = "boarding_pass"
    PHOTO = "photo"
    SCREENSHOT = "screenshot"
    VIDEO = "video"
    AUDIO_TRACK = "audio_track"
    SOURCE_CODE = "source_code"
    CONFIG = "config"
    INSTALLER = "installer"
    ARCHIVE = "archive"
    LOG = "log"
    DATASET = "dataset"
    NOTES = "notes"
