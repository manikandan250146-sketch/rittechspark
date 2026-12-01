from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class FloodSegmentationResult:
    mask: np.ndarray
    overlay_bgr: np.ndarray
    flood_coverage_pct: float
    water_polygon_count: int
    polygons_px: List[List[Tuple[int, int]]]
    segmentation_confidence: float
    method_notes: str


class FloodSegmenter:
    """
    Deterministic multi-cue optical floodwater segmenter.
    Combines muddy-water chromaticity, dark/sky-reflective water cues,
    and local texture smoothness suppression to reject high-frequency foliage/rooftops.
    """

    def __init__(self, min_region_ratio: float = 0.0015) -> None:
        self.min_region_ratio = min_region_ratio

    def segment(self, image_bgr: np.ndarray) -> FloodSegmentationResult:
        h, w = image_bgr.shape[:2]
        total_pixels = float(h * w)

        hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

        h_ch, s_ch, v_ch = cv2.split(hsv)
        _, a_ch, b_ch = cv2.split(lab)

        # Texture energy: water exhibits lower local gradient variance than trees/roofs
        grad_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = cv2.magnitude(grad_x, grad_y)
        smooth_grad = cv2.GaussianBlur(grad_mag, (11, 11), 0)
        low_texture = (smooth_grad < 28.0).astype(np.uint8) * 255

        # Cue 1: Silty / muddy floodwater (ochre-brown/khaki, moderate saturation, moderate value)
        muddy_mask = (
            (h_ch >= 8)
            & (h_ch <= 34)
            & (s_ch >= 22)
            & (s_ch <= 165)
            & (v_ch >= 55)
            & (v_ch <= 215)
            & (b_ch >= 128)
            & (a_ch >= 118)
            & (a_ch <= 152)
        ).astype(np.uint8) * 255

        # Cue 2: Standing / sky-reflective / turbid bluish-grey water
        standing_mask = (
            (s_ch <= 75)
            & (v_ch >= 45)
            & (v_ch <= 185)
            & (b_ch >= 100)
            & (b_ch <= 138)
            & (a_ch >= 115)
            & (a_ch <= 138)
        ).astype(np.uint8) * 255

        # Exclude deep pure shadows (very low brightness) and bright white concrete/glare
        valid_luma = ((v_ch >= 42) & (v_ch <= 220)).astype(np.uint8) * 255

        combined = cv2.bitwise_or(muddy_mask, standing_mask)
        combined = cv2.bitwise_and(combined, low_texture)
        combined = cv2.bitwise_and(combined, valid_luma)

        # Morphological cleanup
        k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        k_med = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
        cleaned = cv2.morphologyEx(combined, cv2.MORPH_OPEN, k_small)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, k_med)

        # Filter out tiny noise fragments
        contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        min_area = max(120.0, total_pixels * self.min_region_ratio)
        filtered_mask = np.zeros((h, w), dtype=np.uint8)
        polygons_px: List[List[Tuple[int, int]]] = []

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area >= min_area:
                cv2.drawContours(filtered_mask, [cnt], -1, 255, thickness=cv2.FILLED)
                epsilon = 0.012 * cv2.arcLength(cnt, True)
                approx = cv2.approxPolyDP(cnt, epsilon, True)
                pts = [(int(pt[0][0]), int(pt[0][1])) for pt in approx]
                if len(pts) >= 3:
                    polygons_px.append(pts)

        flood_pixels = float(np.count_nonzero(filtered_mask))
        coverage_pct = round((flood_pixels / total_pixels) * 100.0, 2) if total_pixels > 0 else 0.0

        # Confidence reflects smoothness consistency inside the predicted water region
        if flood_pixels > 0:
            mean_water_grad = float(np.mean(smooth_grad[filtered_mask > 0]))
            conf = max(0.35, min(0.92, 0.90 - (mean_water_grad / 55.0)))
        else:
            conf = 0.80

        # Semi-transparent electric-blue floodwater overlay + crisp contour lines
        overlay = image_bgr.copy()
        tint = np.zeros_like(image_bgr)
        tint[filtered_mask > 0] = (235, 165, 25)  # BGR: electric cyan-blue
        overlay = cv2.addWeighted(overlay, 1.0, tint, 0.42, 0)
        for pts in polygons_px:
            arr = np.array(pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(overlay, [arr], isClosed=True, color=(255, 210, 60), thickness=2)

        return FloodSegmentationResult(
            mask=filtered_mask,
            overlay_bgr=overlay,
            flood_coverage_pct=coverage_pct,
            water_polygon_count=len(polygons_px),
            polygons_px=polygons_px,
            segmentation_confidence=round(conf, 3),
            method_notes=(
                "Multi-cue OpenCV HSV/LAB water-chromaticity + Sobel texture smoothness mask "
                "(optical proxy; shadows or wet asphalt may contribute uncertainty)."
            ),
        )


def polygons_px_to_geojson(
    polygons_px: List[List[Tuple[int, int]]],
    img_width: int,
    img_height: int,
    latitude: Optional[float],
    longitude: Optional[float],
    aoi_radius_m: float,
    location_provenance: str,
) -> Dict[str, Any]:
    """
    Project image-space flood polygons onto approximate local GeoJSON if georeferenced.
    If unlocated, emit normalized [0,1] pixel-space coordinates tagged explicitly as unlocated.
    """
    features: List[Dict[str, Any]] = []
    is_georef = latitude is not None and longitude is not None and location_provenance != "unlocated_pixel_space"

    if is_georef:
        # Approximate meters-to-degrees conversion around AOI center
        lat_deg_per_m = 1.0 / 111320.0
        lon_deg_per_m = 1.0 / (111320.0 * max(0.15, math.cos(math.radians(latitude))))
        half_span_m = aoi_radius_m * 0.75

    for idx, poly in enumerate(polygons_px):
        ring: List[List[float]] = []
        for x, y in poly:
            nx = (x / max(1, img_width)) - 0.5
            ny = 0.5 - (y / max(1, img_height))
            if is_georef:
                pt_lon = round(longitude + (nx * 2.0 * half_span_m * lon_deg_per_m), 6)
                pt_lat = round(latitude + (ny * 2.0 * half_span_m * lat_deg_per_m), 6)
                ring.append([pt_lon, pt_lat])
            else:
                ring.append([round(x / max(1, img_width), 4), round(y / max(1, img_height), 4)])
        if ring and ring[0] != ring[-1]:
            ring.append(ring[0])
        if len(ring) >= 4:
            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "zone_id": f"flood-poly-{idx + 1}",
                        "location_provenance": location_provenance,
                        "coordinate_space": "WGS84_approximate_aoi" if is_georef else "normalized_pixel_space",
                    },
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [ring],
                    },
                }
            )

    return {
        "type": "FeatureCollection",
        "properties": {
            "location_provenance": location_provenance,
            "is_georeferenced": is_georef,
        },
        "features": features,
    }
