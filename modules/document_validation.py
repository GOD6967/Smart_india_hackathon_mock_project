"""
Module 2 — Document Validation
Validates extracted document data against official standards and rules.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, date
from typing import Dict, List, Optional, Tuple

from modules.ocr_extraction import ExtractedField


# ── ISO 3166-1 alpha-3 country codes (subset of most common) ───────────
_VALID_COUNTRY_CODES = {
    "AFG", "ALB", "DZA", "AND", "AGO", "ARG", "ARM", "AUS", "AUT", "AZE",
    "BHS", "BHR", "BGD", "BRB", "BLR", "BEL", "BLZ", "BEN", "BTN", "BOL",
    "BIH", "BWA", "BRA", "BRN", "BGR", "BFA", "BDI", "KHM", "CMR", "CAN",
    "CPV", "CAF", "TCD", "CHL", "CHN", "COL", "COM", "COG", "COD", "CRI",
    "CIV", "HRV", "CUB", "CYP", "CZE", "DNK", "DJI", "DMA", "DOM", "ECU",
    "EGY", "SLV", "GNQ", "ERI", "EST", "SWZ", "ETH", "FJI", "FIN", "FRA",
    "GAB", "GMB", "GEO", "DEU", "GHA", "GRC", "GRD", "GTM", "GIN", "GNB",
    "GUY", "HTI", "HND", "HUN", "ISL", "IND", "IDN", "IRN", "IRQ", "IRL",
    "ISR", "ITA", "JAM", "JPN", "JOR", "KAZ", "KEN", "KIR", "PRK", "KOR",
    "KWT", "KGZ", "LAO", "LVA", "LBN", "LSO", "LBR", "LBY", "LIE", "LTU",
    "LUX", "MDG", "MWI", "MYS", "MDV", "MLI", "MLT", "MHL", "MRT", "MUS",
    "MEX", "FSM", "MDA", "MCO", "MNG", "MNE", "MAR", "MOZ", "MMR", "NAM",
    "NRU", "NPL", "NLD", "NZL", "NIC", "NER", "NGA", "MKD", "NOR", "OMN",
    "PAK", "PLW", "PAN", "PNG", "PRY", "PER", "PHL", "POL", "PRT", "QAT",
    "ROU", "RUS", "RWA", "KNA", "LCA", "VCT", "WSM", "SMR", "STP", "SAU",
    "SEN", "SRB", "SYC", "SLE", "SGP", "SVK", "SVN", "SLB", "SOM", "ZAF",
    "SSD", "ESP", "LKA", "SDN", "SUR", "SWE", "CHE", "SYR", "TWN", "TJK",
    "TZA", "THA", "TLS", "TGO", "TON", "TTO", "TUN", "TUR", "TKM", "TUV",
    "UGA", "UKR", "ARE", "GBR", "USA", "URY", "UZB", "VUT", "VEN", "VNM",
    "YEM", "ZMB", "ZWE",
    # Common MRZ-specific codes
    "D<<", "GBD", "GBN", "GBO", "GBP", "GBS", "UTO", "XXA", "XXB", "XXC",
}

# ── Mock blacklist ──────────────────────────────────────────────────────
_BLACKLIST_PASSPORTS = {
    "X0000000", "Z9999999", "FAKE12345", "TEST00001", "BLACKLISTED1",
}
_BLACKLIST_NAMES = {
    "JOHN DOE FAKE", "TEST PERSON", "BANNED TRAVELER",
}


@dataclass
class ValidationCheck:
    """Result of a single validation check."""

    check_name: str
    status: str  # "PASS", "WARN", "FAIL"
    message: str
    severity: int = 0  # 0 = info, 1 = warning, 2 = critical


@dataclass
class ValidationResult:
    """Complete validation report."""

    checks: List[ValidationCheck] = field(default_factory=list)
    passed: int = 0
    warnings: int = 0
    failures: int = 0
    risk_score: float = 0.0  # 0-100


# ── Public API ──────────────────────────────────────────────────────────


def validate_document(
    fields: List[ExtractedField],
    doc_type: str = "passport",
    mrz_lines: Optional[List[str]] = None,
) -> ValidationResult:
    """Run all validation checks against extracted fields.

    Parameters
    ----------
    fields : list[ExtractedField]
        Extracted fields from the OCR module.
    doc_type : str
        Document type (``"passport"``, ``"visa"``, etc.).
    mrz_lines : list[str] or None
        Raw MRZ lines for checksum validation.
    """
    result = ValidationResult()
    field_map = {f.label.lower(): f.value for f in fields}

    # ── 1. Expiry check ────────────────────────────────────────────────
    _check_expiry(result, field_map)

    # ── 2. Date logic (DOB < issue < expiry) ───────────────────────────
    _check_date_logic(result, field_map)

    # ── 3. Document number format ──────────────────────────────────────
    _check_doc_number_format(result, field_map, doc_type)

    # ── 4. Country code validation ─────────────────────────────────────
    _check_country_code(result, field_map)

    # ── 5. Gender value check ──────────────────────────────────────────
    _check_gender(result, field_map)

    # ── 6. MRZ checksum validation ─────────────────────────────────────
    if mrz_lines:
        _check_mrz_checksums(result, mrz_lines)

    # ── 7. Blacklist check ─────────────────────────────────────────────
    _check_blacklist(result, field_map)

    # ── 8. Required fields present ─────────────────────────────────────
    _check_required_fields(result, field_map, doc_type)

    # ── 9. Name plausibility ───────────────────────────────────────────
    _check_name_plausibility(result, field_map)

    # Compute summary counts and risk score
    for check in result.checks:
        if check.status == "PASS":
            result.passed += 1
        elif check.status == "WARN":
            result.warnings += 1
        else:
            result.failures += 1

    total = len(result.checks) or 1
    fail_ratio = result.failures / total
    warn_ratio = result.warnings / total
    result.risk_score = round(min(100, fail_ratio * 70 + warn_ratio * 30) * 100 / 100, 1)

    return result


# ── Check implementations ──────────────────────────────────────────────


def _check_expiry(result: ValidationResult, fm: Dict[str, str]):
    expiry = fm.get("date of expiry") or fm.get("valid until")
    if not expiry:
        result.checks.append(ValidationCheck(
            "Expiry Date", "WARN",
            "No expiry date found in document", 1,
        ))
        return

    parsed = _parse_date(expiry)
    if parsed is None:
        result.checks.append(ValidationCheck(
            "Expiry Date", "WARN",
            f"Could not parse expiry date: {expiry}", 1,
        ))
        return

    if parsed < date.today():
        result.checks.append(ValidationCheck(
            "Expiry Date", "FAIL",
            f"Document expired on {parsed.isoformat()}", 2,
        ))
    else:
        days_left = (parsed - date.today()).days
        if days_left < 90:
            result.checks.append(ValidationCheck(
                "Expiry Date", "WARN",
                f"Document expires soon ({days_left} days remaining)", 1,
            ))
        else:
            result.checks.append(ValidationCheck(
                "Expiry Date", "PASS",
                f"Valid until {parsed.isoformat()} ({days_left} days)", 0,
            ))


def _check_date_logic(result: ValidationResult, fm: Dict[str, str]):
    dob_str = fm.get("date of birth")
    exp_str = fm.get("date of expiry") or fm.get("valid until")
    issue_str = fm.get("valid from") or fm.get("issue date")

    dob = _parse_date(dob_str) if dob_str else None
    exp = _parse_date(exp_str) if exp_str else None
    issue = _parse_date(issue_str) if issue_str else None

    if dob and exp and dob >= exp:
        result.checks.append(ValidationCheck(
            "Date Logic", "FAIL",
            "Date of birth is after or equal to expiry date", 2,
        ))
    elif dob and issue and dob >= issue:
        result.checks.append(ValidationCheck(
            "Date Logic", "FAIL",
            "Date of birth is after or equal to issue date", 2,
        ))
    elif issue and exp and issue >= exp:
        result.checks.append(ValidationCheck(
            "Date Logic", "FAIL",
            "Issue date is after or equal to expiry date", 2,
        ))
    elif dob:
        age = (date.today() - dob).days // 365
        if age < 0 or age > 150:
            result.checks.append(ValidationCheck(
                "Date Logic", "FAIL",
                f"Implausible age derived from DOB: {age} years", 2,
            ))
        else:
            result.checks.append(ValidationCheck(
                "Date Logic", "PASS",
                f"Date sequence is valid (age: {age})", 0,
            ))
    else:
        result.checks.append(ValidationCheck(
            "Date Logic", "WARN",
            "Insufficient date fields for sequence validation", 1,
        ))


def _check_doc_number_format(
    result: ValidationResult, fm: Dict[str, str], doc_type: str,
):
    number = (
        fm.get("passport number")
        or fm.get("visa number")
        or fm.get("license number")
        or fm.get("id number")
        or fm.get("document number")
    )
    if not number:
        result.checks.append(ValidationCheck(
            "Document Number", "WARN",
            "No document number found", 1,
        ))
        return

    clean = number.replace(" ", "").replace("-", "")

    if doc_type == "passport":
        # Most passports: 1-2 letters + 6-7 digits, or 8-9 alphanumeric
        if re.match(r"^[A-Z]{0,2}\d{6,8}$", clean) or re.match(r"^[A-Z0-9]{8,9}$", clean):
            result.checks.append(ValidationCheck(
                "Document Number Format", "PASS",
                f"Passport number '{number}' matches expected format", 0,
            ))
        else:
            result.checks.append(ValidationCheck(
                "Document Number Format", "WARN",
                f"Passport number '{number}' has unusual format", 1,
            ))
    else:
        if re.match(r"^[A-Z0-9\-]{4,20}$", clean):
            result.checks.append(ValidationCheck(
                "Document Number Format", "PASS",
                f"Document number '{number}' format appears valid", 0,
            ))
        else:
            result.checks.append(ValidationCheck(
                "Document Number Format", "WARN",
                f"Document number '{number}' has unusual format", 1,
            ))


def _check_country_code(result: ValidationResult, fm: Dict[str, str]):
    code = fm.get("country code") or fm.get("nationality")
    if not code:
        return

    clean = code.upper().strip()
    if len(clean) == 3 and clean in _VALID_COUNTRY_CODES:
        result.checks.append(ValidationCheck(
            "Country Code", "PASS",
            f"Country code '{clean}' is a valid ISO 3166-1 alpha-3 code", 0,
        ))
    elif len(clean) == 3:
        result.checks.append(ValidationCheck(
            "Country Code", "WARN",
            f"Country code '{clean}' not found in ISO 3166-1 database", 1,
        ))


def _check_gender(result: ValidationResult, fm: Dict[str, str]):
    gender = fm.get("gender")
    if not gender:
        return
    if gender.upper() in {"MALE", "FEMALE", "M", "F", "X"}:
        result.checks.append(ValidationCheck(
            "Gender Field", "PASS",
            f"Gender '{gender}' is valid", 0,
        ))
    else:
        result.checks.append(ValidationCheck(
            "Gender Field", "WARN",
            f"Gender '{gender}' is non-standard", 1,
        ))


def _check_mrz_checksums(result: ValidationResult, mrz_lines: List[str]):
    """Validate MRZ check digits per ICAO 9303."""
    if len(mrz_lines) < 2:
        result.checks.append(ValidationCheck(
            "MRZ Checksum", "WARN",
            "Insufficient MRZ lines for checksum validation", 1,
        ))
        return

    line2 = mrz_lines[-1].ljust(44, "<")

    # Passport number check digit (pos 0-8, check at pos 9)
    pn_ok = _verify_check_digit(line2[0:9], line2[9])
    # DOB check digit (pos 13-18, check at pos 19)
    dob_ok = _verify_check_digit(line2[13:19], line2[19])
    # Expiry check digit (pos 21-26, check at pos 27)
    exp_ok = _verify_check_digit(line2[21:27], line2[27])

    all_ok = pn_ok and dob_ok and exp_ok

    if all_ok:
        result.checks.append(ValidationCheck(
            "MRZ Checksum", "PASS",
            "All MRZ check digits are valid", 0,
        ))
    else:
        failed = []
        if not pn_ok:
            failed.append("passport number")
        if not dob_ok:
            failed.append("date of birth")
        if not exp_ok:
            failed.append("expiry date")
        result.checks.append(ValidationCheck(
            "MRZ Checksum", "FAIL",
            f"Invalid check digit(s) for: {', '.join(failed)}", 2,
        ))


def _check_blacklist(result: ValidationResult, fm: Dict[str, str]):
    pn = (fm.get("passport number") or "").upper().replace(" ", "")
    name = (fm.get("name") or "").upper().strip()

    if pn in _BLACKLIST_PASSPORTS:
        result.checks.append(ValidationCheck(
            "Blacklist Check", "FAIL",
            f"Passport number '{pn}' is BLACKLISTED", 2,
        ))
    elif name in _BLACKLIST_NAMES:
        result.checks.append(ValidationCheck(
            "Blacklist Check", "FAIL",
            f"Name '{name}' is on the BLACKLIST", 2,
        ))
    else:
        result.checks.append(ValidationCheck(
            "Blacklist Check", "PASS",
            "Document holder not found on any watchlist", 0,
        ))


def _check_required_fields(
    result: ValidationResult, fm: Dict[str, str], doc_type: str,
):
    required_map = {
        "passport": ["name", "passport number", "date of birth", "date of expiry"],
        "visa": ["visa number", "valid from", "valid until"],
        "driving_license": ["name", "license number"],
        "national_id": ["name", "id number"],
    }
    required = required_map.get(doc_type, ["name"])
    missing = [f for f in required if f not in fm or not fm[f]]

    if not missing:
        result.checks.append(ValidationCheck(
            "Required Fields", "PASS",
            f"All {len(required)} required fields present", 0,
        ))
    else:
        result.checks.append(ValidationCheck(
            "Required Fields", "WARN",
            f"Missing fields: {', '.join(missing)}", 1,
        ))


def _check_name_plausibility(result: ValidationResult, fm: Dict[str, str]):
    name = fm.get("name", "")
    if not name:
        return
    # Suspicious patterns
    if re.match(r"^(.)\1+$", name.replace(" ", "")):
        result.checks.append(ValidationCheck(
            "Name Plausibility", "FAIL",
            f"Name '{name}' appears to be a repeated character pattern", 2,
        ))
    elif len(name) < 2:
        result.checks.append(ValidationCheck(
            "Name Plausibility", "WARN",
            f"Name '{name}' is suspiciously short", 1,
        ))
    elif len(name) > 80:
        result.checks.append(ValidationCheck(
            "Name Plausibility", "WARN",
            f"Name is unusually long ({len(name)} characters)", 1,
        ))
    else:
        result.checks.append(ValidationCheck(
            "Name Plausibility", "PASS",
            f"Name '{name}' appears plausible", 0,
        ))


# ── Utilities ───────────────────────────────────────────────────────────


def _parse_date(date_str: str) -> Optional[date]:
    """Try to parse a date string in common formats."""
    if not date_str:
        return None
    date_str = date_str.strip()
    formats = [
        "%d/%m/%Y", "%m/%d/%Y", "%Y-%m-%d", "%d-%m-%Y",
        "%d.%m.%Y", "%Y/%m/%d", "%d %b %Y", "%d %B %Y",
    ]
    for fmt in formats:
        try:
            return datetime.strptime(date_str, fmt).date()
        except ValueError:
            continue
    return None


def _verify_check_digit(data: str, check_char: str) -> bool:
    """Verify ICAO 9303 MRZ check digit."""
    try:
        expected = _compute_check_digit(data)
        return str(expected) == check_char
    except (ValueError, IndexError):
        return False


def _compute_check_digit(data: str) -> int:
    """Compute ICAO 9303 check digit for a data string."""
    total = 0
    for i, ch in enumerate(data):
        if ch == "<":
            val = 0
        elif ch.isdigit():
            val = int(ch)
        elif ch.isalpha():
            val = ord(ch.upper()) - 55  # A=10, B=11, ...
        else:
            val = 0
        total += val * _MRZ_WEIGHTS[i % 3]
    return total % 10


_MRZ_WEIGHTS = [7, 3, 1]
