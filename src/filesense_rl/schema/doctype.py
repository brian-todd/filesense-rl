"""DocType taxonomy (v1). Frozen at the end of Phase 4: answer keys depend on it, so
adding, removing, or renaming a type is a schema change (tests/test_schema.py pins it).

`invoice` covers bills received as well as invoices sent (as in RVL-CDIP); which way the
money went comes from the file's event. Problem sets are `notes`; syllabi and product
manuals are `specification`; warranties and insurance claims are `form`."""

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
    CREDIT_CARD_STATEMENT = "credit_card_statement"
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
    ESSAY = "essay"
    CONTRACT = "contract"
    MEDICAL_RECORD = "medical_record"
