"""Phase 1: OpenCV Document Pre-processing (deskew, denoise, quality scoring, rotation detection)."""
from __future__ import annotations

from typing import Any, Dict, Tuple
import cv2
import numpy as np


def estimate_skew_angle(gray: np.ndarray) -> float:
    """Estimate document skew angle in degrees using minAreaRect on dark text pixels."""
    thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1]
    coords = np.column_stack(np.where(thresh > 0))
    if len(coords) < 50:
        return 0.0
    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle
    if abs(angle) > 15:
        return 0.0
    return round(float(angle), 2)


def preprocess_image_bytes(image_bytes: bytes) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Decode uploaded image bytes, compute blur/brightness/skew diagnostics, deskew & denoise."""
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image bytes. Provide a valid PNG/JPG image.")

    # Resize large mobile camera photos immediately so Render Free (0.1 vCPU / 512MB RAM) finishes in <1s
    h0, w0 = img.shape[:2]
    if max(h0, w0) > 1400:
        scale = 1400.0 / max(h0, w0)
        img = cv2.resize(img, (int(w0 * scale), int(h0 * scale)), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    skew_deg = estimate_skew_angle(gray)

    # Deskew if skew > 0.4 deg
    processed = img
    if abs(skew_deg) > 0.4:
        h, w = img.shape[:2]
        mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), skew_deg, 1.0)
        processed = cv2.warpAffine(img, mat, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    # Fast lightweight denoise (replaces slow fastNlMeansDenoisingColored that timed out on Render Free CPU)
    if blur_var < 90:
        processed = cv2.medianBlur(processed, 3)

    quality_label = "clean"
    if blur_var < 120:
        quality_label = "blurred"
    elif brightness < 165:
        quality_label = "low_light"
    elif abs(skew_deg) > 0.8:
        quality_label = "skewed"

    diagnostics = {
        "width": int(img.shape[1]),
        "height": int(img.shape[0]),
        "laplacian_sharpness": round(blur_var, 2),
        "mean_brightness": round(brightness, 2),
        "detected_skew_deg": skew_deg,
        "deskew_applied": abs(skew_deg) > 0.4,
        "inferred_quality": quality_label,
    }
    return processed, diagnostics


def compute_cohens_kappa(annotator_a: list[int], annotator_b: list[int]) -> float:
    """Compute Cohen's Kappa inter-annotator agreement score (Phase 1 KPI >= 0.80)."""
    assert len(annotator_a) == len(annotator_b) and len(annotator_a) > 0
    n = len(annotator_a)
    agree = sum(1 for a, b in zip(annotator_a, annotator_b) if a == b) / n
    p_a1 = sum(annotator_a) / n
    p_b1 = sum(annotator_b) / n
    p_e = (p_a1 * p_b1) + ((1 - p_a1) * (1 - p_b1))
    if p_e >= 1.0:
        return 1.0
    return round((agree - p_e) / (1.0 - p_e), 4)
