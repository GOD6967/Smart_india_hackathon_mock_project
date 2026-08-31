"""
Module 3 — Tampering Detection
Detects digitally or physically altered documents using:
  1. Error Level Analysis (ELA)
  2. EXIF / Metadata Analysis
  3. Noise Consistency Analysis
  4. Clone / Copy-Move Detection (ORB features)
"""

from __future__ import annotations

import io
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageChops, ImageEnhance, ExifTags


@dataclass
class TamperAnalysis:
    """Result of a single tampering sub-analysis."""

    name: str
    score: float  # 0-100 (higher = more suspicious)
    status: str  # "CLEAN", "SUSPICIOUS", "TAMPERED"
    details: str
    visual: Optional[np.ndarray] = None  # annotated image for display


@dataclass
class TamperingResult:
    """Complete tampering detection report."""

    analyses: List[TamperAnalysis] = field(default_factory=list)
    overall_score: float = 0.0
    overall_status: str = "CLEAN"
    flags: List[str] = field(default_factory=list)


# ── Public API ──────────────────────────────────────────────────────────


def detect_tampering(image: Image.Image) -> TamperingResult:
    """Run all tampering detection analyses on *image*.

    Parameters
    ----------
    image : PIL.Image.Image
        The document image to analyze.

    Returns
    -------
    TamperingResult
        Aggregated tampering analysis.
    """
    result = TamperingResult()

    # Run all sub-analyses
    ela = _error_level_analysis(image)
    result.analyses.append(ela)

    meta = _metadata_analysis(image)
    result.analyses.append(meta)

    noise = _noise_consistency_analysis(image)
    result.analyses.append(noise)

    clone = _clone_detection(image)
    result.analyses.append(clone)

    # Aggregate
    scores = [a.score for a in result.analyses]
    result.overall_score = round(sum(scores) / len(scores), 1) if scores else 0
    result.flags = [
        a.details for a in result.analyses if a.status in ("SUSPICIOUS", "TAMPERED")
    ]

    if result.overall_score <= 25:
        result.overall_status = "CLEAN"
    elif result.overall_score <= 55:
        result.overall_status = "SUSPICIOUS"
    else:
        result.overall_status = "TAMPERED"

    return result


# ── 1. Error Level Analysis (ELA) ──────────────────────────────────────


def _error_level_analysis(image: Image.Image, quality: int = 90) -> TamperAnalysis:
    """Detect tampering via JPEG re-compression artefact analysis.

    Tampered regions will show higher error levels because they were
    compressed at a different quality than the rest of the image.
    """
    try:
        rgb = image.convert("RGB")

        # Re-save at known quality
        buf = io.BytesIO()
        rgb.save(buf, "JPEG", quality=quality)
        buf.seek(0)
        recompressed = Image.open(buf).convert("RGB")

        # Pixel-level difference
        diff = ImageChops.difference(rgb, recompressed)

        # Compute stats
        diff_array = np.array(diff, dtype=np.float64)
        extrema = diff.getextrema()
        max_diff = max(ex[1] for ex in extrema)

        # Enhance for visualisation
        if max_diff > 0:
            scale = 255.0 / max_diff
            enhanced = ImageEnhance.Brightness(diff).enhance(scale)
        else:
            enhanced = diff

        ela_vis = np.array(enhanced)

        # Scoring heuristic: high mean difference → suspicious
        mean_diff = diff_array.mean()
        std_diff = diff_array.std()

        # Identify regions with abnormally high error levels
        threshold = mean_diff + 2 * std_diff
        hot_pixels = (diff_array.mean(axis=2) > threshold).sum()
        total_pixels = diff_array.shape[0] * diff_array.shape[1]
        hot_ratio = hot_pixels / total_pixels if total_pixels > 0 else 0

        # Map to 0-100 score
        score = min(100, hot_ratio * 500 + mean_diff * 3)
        score = round(score, 1)

        if score <= 20:
            status = "CLEAN"
            detail = f"Uniform error levels detected (mean diff: {mean_diff:.2f}). No significant tampering indicators."
        elif score <= 50:
            status = "SUSPICIOUS"
            detail = f"Some regions show higher error levels (hot ratio: {hot_ratio:.3%}). Possible editing detected."
        else:
            status = "TAMPERED"
            detail = f"Significant error level inconsistencies (hot ratio: {hot_ratio:.3%}). Strong indicators of manipulation."

        return TamperAnalysis("Error Level Analysis (ELA)", score, status, detail, ela_vis)

    except Exception as e:
        return TamperAnalysis(
            "Error Level Analysis (ELA)", 0, "CLEAN",
            f"ELA could not be performed: {e}",
        )


# ── 2. Metadata (EXIF) Analysis ────────────────────────────────────────


def _metadata_analysis(image: Image.Image) -> TamperAnalysis:
    """Check image metadata for signs of editing."""
    flags: List[str] = []
    score = 0.0

    exif_data = {}
    try:
        raw_exif = image._getexif()  # type: ignore[attr-defined]
        if raw_exif:
            for tag_id, value in raw_exif.items():
                tag = ExifTags.TAGS.get(tag_id, str(tag_id))
                exif_data[tag] = value
    except (AttributeError, Exception):
        pass

    if not exif_data:
        # No EXIF can be suspicious (stripped) or normal (screenshot/scan)
        flags.append("No EXIF metadata found — may be stripped or a scan")
        score += 15
    else:
        # Check for editing software
        software = str(exif_data.get("Software", "")).lower()
        suspicious_sw = [
            "photoshop", "gimp", "paint", "affinity", "lightroom",
            "canva", "pixlr", "snapseed", "figma",
        ]
        if any(sw in software for sw in suspicious_sw):
            flags.append(f"Editing software detected: {exif_data.get('Software')}")
            score += 40

        # Check for modification dates
        original = exif_data.get("DateTimeOriginal")
        modified = exif_data.get("DateTime")
        if original and modified and original != modified:
            flags.append(
                f"Modification timestamp differs from original "
                f"(original: {original}, modified: {modified})"
            )
            score += 25

        # Check image dimensions vs typical document dimensions
        width = exif_data.get("ExifImageWidth") or exif_data.get("ImageWidth")
        height = exif_data.get("ExifImageHeight") or exif_data.get("ImageLength")
        if width and height:
            try:
                w, h = int(width), int(height)
                if w < 200 or h < 200:
                    flags.append(f"Very low resolution ({w}x{h}) — possible thumbnail")
                    score += 15
            except (ValueError, TypeError):
                pass

    score = min(100, score)

    if score <= 15:
        status = "CLEAN"
    elif score <= 40:
        status = "SUSPICIOUS"
    else:
        status = "TAMPERED"

    detail = "; ".join(flags) if flags else "Metadata appears consistent"
    return TamperAnalysis("Metadata Analysis", round(score, 1), status, detail)


# ── 3. Noise Consistency Analysis ──────────────────────────────────────


def _noise_consistency_analysis(image: Image.Image) -> TamperAnalysis:
    """Detect spliced regions via local noise variance analysis.

    Authentic images have relatively uniform noise patterns.
    Spliced or manipulated regions typically exhibit different noise
    characteristics from the surrounding area.
    """
    try:
        gray = np.array(image.convert("L"), dtype=np.float64)

        # Apply high-pass filter to extract noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        noise = gray - blurred

        # Compute local variance in blocks
        block_size = 32
        h, w = noise.shape
        variances: List[float] = []

        for y in range(0, h - block_size, block_size):
            for x in range(0, w - block_size, block_size):
                block = noise[y : y + block_size, x : x + block_size]
                variances.append(np.var(block))

        if not variances:
            return TamperAnalysis(
                "Noise Consistency", 0, "CLEAN",
                "Image too small for noise analysis",
            )

        var_arr = np.array(variances)
        mean_var = var_arr.mean()
        std_var = var_arr.std()

        # Coefficient of variation
        cv = std_var / mean_var if mean_var > 0 else 0

        # Build a noise heatmap for visualisation
        noise_vis = _build_noise_heatmap(noise, block_size, h, w)

        # Scoring: high CV suggests inconsistent noise → tampering
        score = min(100, cv * 80)
        score = round(score, 1)

        if score <= 20:
            status = "CLEAN"
            detail = f"Noise pattern is consistent (CV: {cv:.3f}). No splicing indicators."
        elif score <= 50:
            status = "SUSPICIOUS"
            detail = f"Some noise inconsistency detected (CV: {cv:.3f}). Possible regional editing."
        else:
            status = "TAMPERED"
            detail = f"Significant noise variation (CV: {cv:.3f}). Likely image splicing or compositing."

        return TamperAnalysis("Noise Consistency", score, status, detail, noise_vis)

    except Exception as e:
        return TamperAnalysis(
            "Noise Consistency", 0, "CLEAN",
            f"Noise analysis failed: {e}",
        )


def _build_noise_heatmap(
    noise: np.ndarray, block_size: int, h: int, w: int,
) -> np.ndarray:
    """Create a colour heatmap of local noise variance."""
    bh = h // block_size
    bw = w // block_size
    heatmap = np.zeros((bh, bw), dtype=np.float64)

    for by in range(bh):
        for bx in range(bw):
            block = noise[
                by * block_size : (by + 1) * block_size,
                bx * block_size : (bx + 1) * block_size,
            ]
            heatmap[by, bx] = np.var(block)

    # Normalise to 0-255
    if heatmap.max() > 0:
        heatmap = (heatmap / heatmap.max() * 255).astype(np.uint8)
    else:
        heatmap = heatmap.astype(np.uint8)

    # Resize to original dimensions and apply colour map
    heatmap_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_NEAREST)
    coloured = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
    return cv2.cvtColor(coloured, cv2.COLOR_BGR2RGB)


# ── 4. Clone / Copy-Move Detection ────────────────────────────────────


def _clone_detection(image: Image.Image, min_matches: int = 15) -> TamperAnalysis:
    """Detect copy-paste (clone) manipulation using ORB feature matching.

    If many keypoints in one region match keypoints in another region
    of the same image, it suggests copy-move forgery.
    """
    try:
        gray = np.array(image.convert("L"))

        orb = cv2.ORB_create(nfeatures=2000)
        keypoints, descriptors = orb.detectAndCompute(gray, None)

        if descriptors is None or len(keypoints) < 10:
            return TamperAnalysis(
                "Clone Detection", 0, "CLEAN",
                "Insufficient features for clone analysis",
            )

        # Self-match: match the image's features against itself
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        matches = bf.knnMatch(descriptors, descriptors, k=2)

        clone_matches: List[Tuple[cv2.KeyPoint, cv2.KeyPoint]] = []

        for m_pair in matches:
            if len(m_pair) < 2:
                continue
            m, n = m_pair
            # Skip self-matches (same keypoint)
            if m.queryIdx == m.trainIdx:
                continue
            # Apply Lowe's ratio test + minimum spatial distance
            if m.distance < 0.75 * n.distance:
                pt1 = keypoints[m.queryIdx].pt
                pt2 = keypoints[m.trainIdx].pt
                dist = np.sqrt((pt1[0] - pt2[0]) ** 2 + (pt1[1] - pt2[1]) ** 2)
                if dist > 50:  # Must be spatially distant
                    clone_matches.append(
                        (keypoints[m.queryIdx], keypoints[m.trainIdx])
                    )

        # Visualise matches
        vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
        for kp1, kp2 in clone_matches[:50]:
            pt1 = tuple(map(int, kp1.pt))
            pt2 = tuple(map(int, kp2.pt))
            cv2.circle(vis, pt1, 5, (255, 0, 0), 2)
            cv2.circle(vis, pt2, 5, (0, 0, 255), 2)
            cv2.line(vis, pt1, pt2, (0, 255, 255), 1)

        num_clones = len(clone_matches)
        score = min(100, (num_clones / max(min_matches, 1)) * 60)
        score = round(score, 1)

        if num_clones < min_matches // 2:
            status = "CLEAN"
            detail = f"No significant clone regions detected ({num_clones} feature matches)"
        elif num_clones < min_matches:
            status = "SUSPICIOUS"
            detail = f"Some matching regions found ({num_clones} feature matches). Possible copy-paste."
        else:
            status = "TAMPERED"
            detail = f"Multiple clone regions detected ({num_clones} feature matches). Strong copy-move indicator."

        return TamperAnalysis("Clone Detection", score, status, detail, vis)

    except Exception as e:
        return TamperAnalysis(
            "Clone Detection", 0, "CLEAN",
            f"Clone detection failed: {e}",
        )
