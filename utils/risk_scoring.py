"""
Risk Scoring Engine — Aggregates results from all four modules into a
weighted risk score (0-100) with severity classification.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class ModuleResult:
    """Container for a single module's analysis result."""

    name: str
    score: float  # 0-100 (higher = riskier)
    details: Dict[str, object] = field(default_factory=dict)
    flags: List[str] = field(default_factory=list)


@dataclass
class RiskReport:
    """Final aggregated risk report."""

    overall_score: int
    risk_level: str  # LOW, MEDIUM, HIGH
    risk_color: str
    module_scores: Dict[str, float]
    flags: List[str]
    summary: str


# Weights for each module (must sum to 1.0)
MODULE_WEIGHTS = {
    "ocr_extraction": 0.15,
    "document_validation": 0.25,
    "tampering_detection": 0.35,
    "face_verification": 0.25,
}


def calculate_risk_score(results: Dict[str, ModuleResult]) -> RiskReport:
    """Calculate the weighted risk score from all module results.

    Parameters
    ----------
    results : dict
        Keys are module names matching ``MODULE_WEIGHTS``.  Values are
        ``ModuleResult`` instances.

    Returns
    -------
    RiskReport
        The complete risk report with overall score and classification.
    """
    weighted_sum = 0.0
    total_weight = 0.0
    module_scores: Dict[str, float] = {}
    all_flags: List[str] = []

    for module_name, weight in MODULE_WEIGHTS.items():
        if module_name in results:
            result = results[module_name]
            clamped = max(0.0, min(100.0, result.score))
            weighted_sum += clamped * weight
            total_weight += weight
            module_scores[module_name] = round(clamped, 1)
            all_flags.extend(result.flags)

    # Normalise in case not all modules ran
    overall = int(round(weighted_sum / total_weight)) if total_weight > 0 else 0
    overall = max(0, min(100, overall))

    if overall <= 30:
        level, color = "LOW", "#00d4aa"
    elif overall <= 60:
        level, color = "MEDIUM", "#f0a500"
    else:
        level, color = "HIGH", "#ff4757"

    summary = _build_summary(overall, level, module_scores, all_flags)

    return RiskReport(
        overall_score=overall,
        risk_level=level,
        risk_color=color,
        module_scores=module_scores,
        flags=all_flags,
        summary=summary,
    )


def _build_summary(
    overall: int,
    level: str,
    scores: Dict[str, float],
    flags: List[str],
) -> str:
    """Build a human-readable summary paragraph."""
    lines = [f"Overall Risk Score: {overall}/100 ({level})"]

    label_map = {
        "ocr_extraction": "OCR Confidence Risk",
        "document_validation": "Validation Risk",
        "tampering_detection": "Tampering Risk",
        "face_verification": "Face Verification Risk",
    }
    for key, label in label_map.items():
        if key in scores:
            lines.append(f"  • {label}: {scores[key]}/100")

    if flags:
        lines.append(f"\n⚠️  {len(flags)} flag(s) raised:")
        for f in flags:
            lines.append(f"  - {f}")

    return "\n".join(lines)
