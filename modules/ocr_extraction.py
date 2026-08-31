"""
Module 1 — OCR Extraction
Extracts text and structured fields from identity documents
using EasyOCR and MRZ (Machine Readable Zone) parsing.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import streamlit as st
from PIL import Image

try:
    import easyocr
except ImportError:
    easyocr = None  # type: ignore[assignment]


# ── MRZ character sets ──────────────────────────────────────────────────
_MRZ_CHARS = set("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<")
_MRZ_WEIGHTS = [7, 3, 1]


@dataclass
class ExtractedField:
    """A single extracted field with its value and confidence."""

    label: str
    value: str
    confidence: float = 0.0


@dataclass
class ExtractionResult:
    """Complete OCR extraction result."""

    raw_text: str
    fields: List[ExtractedField] = field(default_factory=list)
    mrz_lines: List[str] = field(default_factory=list)
    overall_confidence: float = 0.0
    doc_type_detected: str = "Unknown"


# ── Public API ──────────────────────────────────────────────────────────


@st.cache_resource(show_spinner=False)
def _get_reader():
    """Load and cache the EasyOCR reader (English)."""
    if easyocr is None:
        return None
    return easyocr.Reader(["en"], gpu=False)


def extract_document(image: Image.Image, doc_type: str = "auto") -> ExtractionResult:
    """Run OCR on *image* and return structured fields.

    Parameters
    ----------
    image : PIL.Image.Image
        The document image.
    doc_type : str
        One of ``"passport"``, ``"visa"``, ``"national_id"``,
        ``"driving_license"``, ``"permit"``, or ``"auto"`` (default).
    """
    reader = _get_reader()
    if reader is None:
        return ExtractionResult(
            raw_text="[EasyOCR not installed]",
            overall_confidence=0.0,
        )

    img_array = np.array(image.convert("RGB"))
    results = reader.readtext(img_array)

    raw_lines: List[str] = []
    confidences: List[float] = []

    for _bbox, text, conf in results:
        raw_lines.append(text)
        confidences.append(conf)

    raw_text = "\n".join(raw_lines)
    avg_conf = sum(confidences) / len(confidences) if confidences else 0.0

    # Detect MRZ
    mrz_lines = _extract_mrz_lines(raw_lines)

    # Auto-detect doc type if needed
    if doc_type == "auto":
        doc_type = _detect_doc_type(raw_text, mrz_lines)

    # Extract structured fields
    fields = _extract_fields(raw_text, mrz_lines, doc_type, confidences)

    return ExtractionResult(
        raw_text=raw_text,
        fields=fields,
        mrz_lines=mrz_lines,
        overall_confidence=round(avg_conf, 3),
        doc_type_detected=doc_type.replace("_", " ").title(),
    )


# ── MRZ parsing ────────────────────────────────────────────────────────


def _extract_mrz_lines(raw_lines: List[str]) -> List[str]:
    """Identify and clean MRZ lines from raw OCR output."""
    mrz: List[str] = []
    for line in raw_lines:
        cleaned = line.upper().replace(" ", "")
        # MRZ lines are 30, 36, or 44 chars long and mostly MRZ chars
        if len(cleaned) >= 28:
            mrz_ratio = sum(1 for c in cleaned if c in _MRZ_CHARS) / len(cleaned)
            if mrz_ratio > 0.85:
                mrz.append(cleaned)
    return mrz


def _parse_mrz_td3(lines: List[str]) -> Dict[str, Tuple[str, float]]:
    """Parse TD3 (passport-size) MRZ: 2 lines × 44 chars."""
    fields: Dict[str, Tuple[str, float]] = {}
    if len(lines) < 2:
        return fields

    line1 = lines[0].ljust(44, "<")
    line2 = lines[1].ljust(44, "<")

    # Line 1: Type, Country, Name
    doc_type_code = line1[0:2].replace("<", "")
    country = line1[2:5].replace("<", "")
    name_part = line1[5:44]
    parts = name_part.split("<<", 1)
    surname = parts[0].replace("<", " ").strip() if parts else ""
    given = parts[1].replace("<", " ").strip() if len(parts) > 1 else ""
    full_name = f"{given} {surname}".strip()

    fields["Document Type"] = (doc_type_code or "P", 0.9)
    fields["Country Code"] = (country, 0.95)
    fields["Name"] = (full_name, 0.9)

    # Line 2: Passport No, Nationality, DOB, Gender, Expiry
    passport_no = line2[0:9].replace("<", "")
    nationality = line2[10:13].replace("<", "")
    dob_raw = line2[13:19]
    gender = line2[20:21].replace("<", "")
    expiry_raw = line2[21:27]

    fields["Passport Number"] = (passport_no, 0.92)
    fields["Nationality"] = (nationality, 0.93)
    fields["Date of Birth"] = (_format_mrz_date(dob_raw), 0.9)
    fields["Gender"] = (_expand_gender(gender), 0.95)
    fields["Date of Expiry"] = (_format_mrz_date(expiry_raw), 0.9)

    return fields


def _format_mrz_date(raw: str) -> str:
    """Convert YYMMDD to DD/MM/YYYY (best-effort)."""
    if len(raw) < 6 or not raw.isdigit():
        return raw
    yy, mm, dd = raw[:2], raw[2:4], raw[4:6]
    year = int(yy)
    prefix = "19" if year > 50 else "20"
    return f"{dd}/{mm}/{prefix}{yy}"


def _expand_gender(code: str) -> str:
    return {"M": "Male", "F": "Female"}.get(code.upper(), code or "Unknown")


# ── Field extraction by document type ──────────────────────────────────


def _detect_doc_type(text: str, mrz: List[str]) -> str:
    """Heuristic document type detection."""
    upper = text.upper()
    if mrz and len(mrz) >= 2 and len(mrz[0]) >= 40:
        return "passport"
    if any(kw in upper for kw in ["VISA", "ENTRY", "CONSULATE", "EMBASSY"]):
        return "visa"
    if any(kw in upper for kw in ["DRIVING", "LICENSE", "LICENCE", "DL NO"]):
        return "driving_license"
    if any(kw in upper for kw in ["NATIONAL", "IDENTITY", "CITIZEN", "AADHAAR", "AADHAR"]):
        return "national_id"
    if any(kw in upper for kw in ["PERMIT", "AUTHORIZATION", "WORK PERMIT"]):
        return "permit"
    if mrz:
        return "passport"
    return "unknown"


def _extract_fields(
    raw: str,
    mrz: List[str],
    doc_type: str,
    confidences: List[float],
) -> List[ExtractedField]:
    """Extract structured fields based on document type."""
    fields: List[ExtractedField] = []
    avg_c = sum(confidences) / len(confidences) if confidences else 0.5

    if doc_type == "passport":
        return _extract_passport_fields(raw, mrz, avg_c)
    elif doc_type == "visa":
        return _extract_visa_fields(raw, avg_c)
    elif doc_type == "driving_license":
        return _extract_dl_fields(raw, avg_c)
    elif doc_type == "national_id":
        return _extract_id_fields(raw, avg_c)
    else:
        return _extract_generic_fields(raw, avg_c)


def _extract_passport_fields(
    raw: str, mrz: List[str], avg_conf: float,
) -> List[ExtractedField]:
    """Extract passport fields — prefers MRZ data, falls back to raw OCR."""
    fields: List[ExtractedField] = []

    # Try MRZ first
    if mrz:
        parsed = _parse_mrz_td3(mrz)
        for label, (value, conf) in parsed.items():
            if value:
                fields.append(ExtractedField(label, value, conf))
        if fields:
            return fields

    # Fallback: regex on raw text
    _try_add(fields, "Name", _regex_find(r"(?:name|nom)[:\s]*([A-Za-z\s]+)", raw), avg_conf)
    _try_add(fields, "Passport Number", _regex_find(r"(?:passport\s*(?:no|number|#))[:\s]*([A-Z0-9]+)", raw), avg_conf)
    _try_add(fields, "Nationality", _regex_find(r"(?:nationality|nationalite)[:\s]*([A-Za-z\s]+)", raw), avg_conf)
    _try_add(fields, "Date of Birth", _regex_find(r"(?:date\s*of\s*birth|dob|born)[:\s]*([\d/.\-]+)", raw), avg_conf)
    _try_add(fields, "Date of Expiry", _regex_find(r"(?:expir|valid\s*until|exp)[:\s]*([\d/.\-]+)", raw), avg_conf)
    _try_add(fields, "Gender", _regex_find(r"(?:sex|gender)[:\s]*([MFmf](?:ale)?)", raw), avg_conf)

    return fields


def _extract_visa_fields(raw: str, avg_conf: float) -> List[ExtractedField]:
    fields: List[ExtractedField] = []
    _try_add(fields, "Visa Number", _regex_find(r"(?:visa\s*(?:no|number|#))[:\s]*([A-Z0-9]+)", raw), avg_conf)
    _try_add(fields, "Visa Type", _regex_find(r"(?:type|category)[:\s]*([A-Za-z0-9\-\s]+?)(?:\n|$)", raw), avg_conf)
    _try_add(fields, "Valid From", _regex_find(r"(?:from|issue|entry)[:\s]*([\d/.\-]+)", raw), avg_conf)
    _try_add(fields, "Valid Until", _regex_find(r"(?:to|until|expir)[:\s]*([\d/.\-]+)", raw), avg_conf)
    _try_add(fields, "Duration of Stay", _regex_find(r"(?:duration|stay)[:\s]*(\d+\s*(?:days?|months?))", raw), avg_conf)
    _try_add(fields, "Entries", _regex_find(r"(?:entries|entry)[:\s]*(single|multiple|mult)", raw), avg_conf)
    return fields


def _extract_dl_fields(raw: str, avg_conf: float) -> List[ExtractedField]:
    fields: List[ExtractedField] = []
    _try_add(fields, "Name", _regex_find(r"(?:name)[:\s]*([A-Za-z\s]+)", raw), avg_conf)
    _try_add(fields, "License Number", _regex_find(r"(?:dl\s*no|license\s*(?:no|number|#))[:\s]*([A-Z0-9\-]+)", raw), avg_conf)
    _try_add(fields, "Date of Birth", _regex_find(r"(?:dob|date\s*of\s*birth|born)[:\s]*([\d/.\-]+)", raw), avg_conf)
    _try_add(fields, "Valid Until", _regex_find(r"(?:valid|expir)[:\s]*([\d/.\-]+)", raw), avg_conf)
    _try_add(fields, "Class", _regex_find(r"(?:class|category)[:\s]*([A-Za-z0-9]+)", raw), avg_conf)
    return fields


def _extract_id_fields(raw: str, avg_conf: float) -> List[ExtractedField]:
    fields: List[ExtractedField] = []
    _try_add(fields, "Name", _regex_find(r"(?:name|nom)[:\s]*([A-Za-z\s]+)", raw), avg_conf)
    _try_add(fields, "ID Number", _regex_find(r"(?:id\s*(?:no|number|#)|aadhaar|uid)[:\s]*([A-Z0-9\s\-]+)", raw), avg_conf)
    _try_add(fields, "Date of Birth", _regex_find(r"(?:dob|date\s*of\s*birth|born)[:\s]*([\d/.\-]+)", raw), avg_conf)
    _try_add(fields, "Gender", _regex_find(r"(?:sex|gender)[:\s]*([A-Za-z]+)", raw), avg_conf)
    _try_add(fields, "Address", _regex_find(r"(?:address|addr)[:\s]*(.+?)(?:\n|$)", raw), avg_conf * 0.8)
    return fields


def _extract_generic_fields(raw: str, avg_conf: float) -> List[ExtractedField]:
    fields: List[ExtractedField] = []
    _try_add(fields, "Name", _regex_find(r"(?:name|nom)[:\s]*([A-Za-z\s]+)", raw), avg_conf)
    _try_add(fields, "Document Number", _regex_find(r"(?:no|number|#)[:\s]*([A-Z0-9\-]+)", raw), avg_conf)
    _try_add(fields, "Date", _regex_find(r"([\d]{1,2}[/.\-][\d]{1,2}[/.\-][\d]{2,4})", raw), avg_conf)
    return fields


# ── Helpers ─────────────────────────────────────────────────────────────


def _regex_find(pattern: str, text: str) -> Optional[str]:
    """Return the first capture group match or None."""
    m = re.search(pattern, text, re.IGNORECASE)
    return m.group(1).strip() if m else None


def _try_add(
    fields: List[ExtractedField],
    label: str,
    value: Optional[str],
    conf: float,
):
    """Add a field if its value is not None or empty."""
    if value:
        fields.append(ExtractedField(label, value, round(conf, 3)))
