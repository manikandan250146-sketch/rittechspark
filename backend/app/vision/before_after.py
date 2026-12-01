from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
from skimage.metrics import structural_similarity as ssim

from app.vision.flood_segmenter import FloodSegmenter


@dataclass
class BeforeAfterResult:
    comparison_bgr: np.ndarray
    before_flood_pct: float
    after_flood_pct: float
    flood_delta_pct: float
    new_inundation_pct: float
    receded_pct: float
    ssim_score: float
    alignment_method: str
    before_timestamp: Optional[str] = None
    after_timestamp: Optional[str] = None


def _align_before_to_after(before_bgr: np.ndarray, after_bgr: np.ndarray) -> Tuple[np.ndarray, str]:
    h, w = after_bgr.shape[:2]
    before_resized = cv2.resize(before_bgr, (w, h), interpolation=cv2.INTER_AREA)

    gray_b = cv2.cvtColor(before_resized, cv2.COLOR_BGR2GRAY)
    gray_a = cv2.cvtColor(after_bgr, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(800)
    kp1, des1 = orb.detectAndCompute(gray_b, None)
    kp2, des2 = orb.detectAndCompute(gray_a, None)

    if des1 is None or des2 is None or len(kp1) < 12 or len(kp2) < 12:
        return before_resized, "direct_resize_fallback"

    bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(bf.match(des1, des2), key=lambda m: m.distance)
    good = [m for m in matches[:80] if m.distance < 55]

    if len(good) < 10:
        return before_resized, "direct_resize_fallback"

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    matrix, _ = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    if matrix is None:
        return before_resized, "direct_resize_fallback"

    aligned = cv2.warpPerspective(before_resized, matrix, (w, h))
    return aligned, f"orb_ransac_homography ({len(good)} matches)"


def compare_before_after(
    before_bgr: np.ndarray,
    after_bgr: np.ndarray,
    segmenter: FloodSegmenter | None = None,
    *,
    before_timestamp: Optional[str] = None,
    after_timestamp: Optional[str] = None,
) -> BeforeAfterResult:
    seg = segmenter or FloodSegmenter()
    aligned_before, align_method = _align_before_to_after(before_bgr, after_bgr)

    before_seg = seg.segment(aligned_before)
    after_seg = seg.segment(after_bgr)

    total_px = float(after_bgr.shape[0] * after_bgr.shape[1]) or 1.0
    new_flood_mask = cv2.bitwise_and(after_seg.mask, cv2.bitwise_not(before_seg.mask))
    receded_mask = cv2.bitwise_and(before_seg.mask, cv2.bitwise_not(after_seg.mask))

    new_inundation_pct = round((float(np.count_nonzero(new_flood_mask)) / total_px) * 100.0, 2)
    receded_pct = round((float(np.count_nonzero(receded_mask)) / total_px) * 100.0, 2)

    gray_b = cv2.cvtColor(aligned_before, cv2.COLOR_BGR2GRAY)
    gray_a = cv2.cvtColor(after_bgr, cv2.COLOR_BGR2GRAY)
    ssim_val = float(ssim(gray_b, gray_a, data_range=255))
    delta_pct = round(after_seg.flood_coverage_pct - before_seg.flood_coverage_pct, 2)

    h, w = after_bgr.shape[:2]
    delta_vis = after_bgr.copy()
    change_tint = np.zeros_like(after_bgr)
    change_tint[new_flood_mask > 0] = (50, 70, 245)  # Crimson = Newly inundated
    change_tint[receded_mask > 0] = (90, 200, 50)    # Green = Receded water
    delta_vis = cv2.addWeighted(delta_vis, 1.0, change_tint, 0.52, 0)

    def _label(img: np.ndarray, text: str) -> np.ndarray:
        out = img.copy()
        cv2.rectangle(out, (0, 0), (w, 34), (15, 23, 42), -1)
        cv2.putText(out, text, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (240, 248, 255), 2)
        return out

    b_tag = f" ({before_timestamp})" if before_timestamp else ""
    a_tag = f" ({after_timestamp})" if after_timestamp else ""
    p1 = _label(aligned_before, f"BEFORE{b_tag}: {before_seg.flood_coverage_pct:.1f}% water")
    p2 = _label(after_seg.overlay_bgr, f"AFTER{a_tag}: {after_seg.flood_coverage_pct:.1f}% water")
    p3 = _label(delta_vis, f"CHANGE: +{new_inundation_pct:.1f}% new / -{receded_pct:.1f}% receded | SSIM {ssim_val:.2f}")

    comparison = np.hstack([p1, p2, p3])
    if comparison.shape[1] > 1920:
        scale = 1920.0 / comparison.shape[1]
        comparison = cv2.resize(comparison, (1920, int(comparison.shape[0] * scale)))

    return BeforeAfterResult(
        comparison_bgr=comparison,
        before_flood_pct=before_seg.flood_coverage_pct,
        after_flood_pct=after_seg.flood_coverage_pct,
        flood_delta_pct=delta_pct,
        new_inundation_pct=new_inundation_pct,
        receded_pct=receded_pct,
        ssim_score=round(ssim_val, 3),
        alignment_method=align_method,
        before_timestamp=before_timestamp,
        after_timestamp=after_timestamp,
    )
