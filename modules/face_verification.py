"""
Module 4 — Face Verification
Ensures the document owner matches the presented individual using
MediaPipe for face detection and histogram + structural comparison
for face matching (no TensorFlow dependency).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

try:
    import mediapipe as mp
except ImportError:
    mp = None  # type: ignore[assignment]


@dataclass
class FaceInfo:
    """Detected face information."""

    bbox: Tuple[int, int, int, int]  # x, y, w, h
    confidence: float
    cropped: Optional[np.ndarray] = None  # cropped face region (RGB)


@dataclass
class VerificationResult:
    """Face verification report."""

    match: bool = False
    confidence: float = 0.0
    distance: float = 1.0
    model_used: str = ""
    doc_face: Optional[np.ndarray] = None
    live_face: Optional[np.ndarray] = None
    doc_faces_found: int = 0
    live_faces_found: int = 0
    status: str = "UNKNOWN"  # MATCH, MISMATCH, ERROR
    detail: str = ""
    risk_score: float = 50.0  # 0-100


# ── Public API ──────────────────────────────────────────────────────────


def verify_faces(
    doc_image: Image.Image,
    live_image: Image.Image,
    model_name: str = "Histogram+SSIM",
    distance_metric: str = "cosine",
) -> VerificationResult:
    """Compare the face in a document photo with a live capture.

    Uses a multi-signal approach:
      1. Histogram comparison (colour distribution)
      2. Structural similarity (SSIM-like)
      3. Feature matching (ORB keypoints)

    Parameters
    ----------
    doc_image : PIL.Image.Image
        The document image containing the holder's photo.
    live_image : PIL.Image.Image
        The live webcam capture or selfie.
    """
    result = VerificationResult(model_used=model_name)

    # ── Detect faces ────────────────────────────────────────────────
    doc_faces = detect_faces(doc_image)
    live_faces = detect_faces(live_image)

    result.doc_faces_found = len(doc_faces)
    result.live_faces_found = len(live_faces)

    if not doc_faces:
        result.status = "ERROR"
        result.detail = "No face detected in the document image"
        result.risk_score = 80
        return result

    if not live_faces:
        result.status = "ERROR"
        result.detail = "No face detected in the live capture"
        result.risk_score = 80
        return result

    # Use the highest-confidence face from each
    doc_face = max(doc_faces, key=lambda f: f.confidence)
    live_face = max(live_faces, key=lambda f: f.confidence)

    result.doc_face = doc_face.cropped
    result.live_face = live_face.cropped

    # ── Compare faces ───────────────────────────────────────────────
    try:
        # Resize both crops to the same size for comparison
        target_size = (150, 150)
        doc_crop = cv2.resize(doc_face.cropped, target_size)
        live_crop = cv2.resize(live_face.cropped, target_size)

        # Signal 1: Histogram comparison (colour distribution similarity)
        hist_score = _histogram_similarity(doc_crop, live_crop)

        # Signal 2: Structural similarity (luminance + contrast + structure)
        ssim_score = _structural_similarity(doc_crop, live_crop)

        # Signal 3: ORB feature matching
        feature_score = _feature_match_score(doc_crop, live_crop)

        # Weighted combination
        # Histogram is less reliable for faces (different lighting),
        # SSIM captures structural similarity well,
        # Feature matching captures local patterns
        combined = hist_score * 0.25 + ssim_score * 0.45 + feature_score * 0.30
        combined = max(0.0, min(1.0, combined))

        result.confidence = round(combined * 100, 1)
        result.distance = round(1 - combined, 4)

        # Threshold for match decision
        threshold = 0.42
        result.match = combined >= threshold

        if result.match:
            result.status = "MATCH"
            result.detail = (
                f"Faces MATCH with {result.confidence:.1f}% confidence "
                f"(hist: {hist_score:.2f}, ssim: {ssim_score:.2f}, "
                f"feat: {feature_score:.2f})"
            )
            result.risk_score = max(0, 100 - result.confidence)
        else:
            result.status = "MISMATCH"
            result.detail = (
                f"Faces DO NOT MATCH — confidence {result.confidence:.1f}% "
                f"(threshold: {threshold*100:.0f}%). "
                f"Scores — hist: {hist_score:.2f}, ssim: {ssim_score:.2f}, "
                f"feat: {feature_score:.2f}. Possible identity fraud."
            )
            result.risk_score = min(100, 60 + (1 - combined) * 40)

    except Exception as e:
        result.status = "ERROR"
        result.detail = f"Face comparison failed: {str(e)}"
        result.risk_score = 50

    return result


# ── Comparison algorithms ──────────────────────────────────────────────


def _histogram_similarity(img1: np.ndarray, img2: np.ndarray) -> float:
    """Compare colour histograms using correlation.

    Returns a value in [0, 1] where 1 = identical distribution.
    """
    scores = []
    for channel in range(3):
        hist1 = cv2.calcHist([img1], [channel], None, [64], [0, 256])
        hist2 = cv2.calcHist([img2], [channel], None, [64], [0, 256])
        cv2.normalize(hist1, hist1)
        cv2.normalize(hist2, hist2)
        score = cv2.compareHist(hist1, hist2, cv2.HISTCMP_CORREL)
        scores.append(max(0, score))  # Clip negative correlations
    return sum(scores) / len(scores)


def _structural_similarity(img1: np.ndarray, img2: np.ndarray) -> float:
    """Compute a simplified SSIM between two images.

    Based on luminance, contrast, and structure comparison.
    Returns a value in [0, 1].
    """
    gray1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY).astype(np.float64)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY).astype(np.float64)

    C1 = 6.5025  # (0.01 * 255)^2
    C2 = 58.5225  # (0.03 * 255)^2

    mu1 = cv2.GaussianBlur(gray1, (11, 11), 1.5)
    mu2 = cv2.GaussianBlur(gray2, (11, 11), 1.5)

    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = cv2.GaussianBlur(gray1 ** 2, (11, 11), 1.5) - mu1_sq
    sigma2_sq = cv2.GaussianBlur(gray2 ** 2, (11, 11), 1.5) - mu2_sq
    sigma12 = cv2.GaussianBlur(gray1 * gray2, (11, 11), 1.5) - mu1_mu2

    numerator = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
    denominator = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)

    ssim_map = numerator / denominator
    mean_ssim = float(np.mean(ssim_map))

    return max(0.0, min(1.0, (mean_ssim + 1) / 2))  # Map [-1,1] -> [0,1]


def _feature_match_score(img1: np.ndarray, img2: np.ndarray) -> float:
    """Compare two face crops using ORB feature matching.

    Returns a value in [0, 1] based on the ratio of good matches.
    """
    gray1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY)

    orb = cv2.ORB_create(nfeatures=500)
    kp1, des1 = orb.detectAndCompute(gray1, None)
    kp2, des2 = orb.detectAndCompute(gray2, None)

    if des1 is None or des2 is None or len(kp1) < 5 or len(kp2) < 5:
        return 0.3  # Low confidence default

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
    matches = bf.knnMatch(des1, des2, k=2)

    good_matches = 0
    total_matches = 0
    for m_pair in matches:
        if len(m_pair) == 2:
            m, n = m_pair
            total_matches += 1
            if m.distance < 0.75 * n.distance:
                good_matches += 1

    if total_matches == 0:
        return 0.2

    ratio = good_matches / total_matches
    # Scale up — even 0.15 ratio is decent for face matching
    return min(1.0, ratio * 3.0)


# ── Face detection ─────────────────────────────────────────────────────


def detect_faces(image: Image.Image) -> List[FaceInfo]:
    """Detect faces in *image* using MediaPipe.

    Falls back to OpenCV Haar Cascade if MediaPipe is unavailable.
    """
    img_array = np.array(image.convert("RGB"))

    if mp is not None:
        faces = _detect_faces_mediapipe(img_array)
        if faces:
            return faces

    return _detect_faces_opencv(img_array)


def _detect_faces_mediapipe(img_rgb: np.ndarray) -> List[FaceInfo]:
    """Detect faces using MediaPipe Face Detection."""
    faces: List[FaceInfo] = []

    try:
        mp_face = mp.solutions.face_detection
        with mp_face.FaceDetection(
            model_selection=1,  # Full range model
            min_detection_confidence=0.3,
        ) as detector:
            results = detector.process(img_rgb)

            if not results.detections:
                return faces

            h, w, _ = img_rgb.shape
            for detection in results.detections:
                bbox = detection.location_data.relative_bounding_box
                x = max(0, int(bbox.xmin * w))
                y = max(0, int(bbox.ymin * h))
                bw = min(int(bbox.width * w), w - x)
                bh = min(int(bbox.height * h), h - y)
                conf = detection.score[0] if detection.score else 0.5

                # Padding for better crop
                pad = int(max(bw, bh) * 0.2)
                x1 = max(0, x - pad)
                y1 = max(0, y - pad)
                x2 = min(w, x + bw + pad)
                y2 = min(h, y + bh + pad)

                cropped = img_rgb[y1:y2, x1:x2].copy()
                if cropped.size > 0:
                    faces.append(FaceInfo((x, y, bw, bh), conf, cropped))

    except Exception:
        pass

    return faces


def _detect_faces_opencv(img_rgb: np.ndarray) -> List[FaceInfo]:
    """Fallback face detection using OpenCV Haar Cascade."""
    faces: List[FaceInfo] = []
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    try:
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(cascade_path)
        detections = cascade.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30),
        )

        h, w = gray.shape
        for (x, y, bw, bh) in detections:
            pad = int(max(bw, bh) * 0.15)
            x1 = max(0, x - pad)
            y1 = max(0, y - pad)
            x2 = min(w, x + bw + pad)
            y2 = min(h, y + bh + pad)
            cropped = img_rgb[y1:y2, x1:x2].copy()
            if cropped.size > 0:
                faces.append(FaceInfo((x, y, bw, bh), 0.7, cropped))

    except Exception:
        pass

    return faces


def draw_face_boxes(
    image: Image.Image,
    faces: List[FaceInfo],
    color: Tuple[int, int, int] = (0, 212, 170),
) -> np.ndarray:
    """Draw bounding boxes around detected faces. Returns annotated RGB array."""
    img = np.array(image.convert("RGB")).copy()
    for face in faces:
        x, y, w, h = face.bbox
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 2)
        label = f"{face.confidence:.0%}"
        cv2.putText(
            img, label, (x, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2,
        )
    return img
