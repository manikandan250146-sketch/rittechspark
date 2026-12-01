from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import cv2
import numpy as np
import piexif
from PIL import Image

from app.config import settings


def _deg_to_dms_rational(deg_float: float):
    d = int(abs(deg_float))
    m_float = (abs(deg_float) - d) * 60
    m = int(m_float)
    s = round((m_float - m) * 60 * 100)
    return ((d, 1), (m, 1), (s, 100))


def _save_jpeg_with_exif_gps(bgr_img: np.ndarray, out_path: Path, lat: float, lon: float) -> None:
    rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    gps_ifd = {
        piexif.GPSIFD.GPSLatitudeRef: b"N" if lat >= 0 else b"S",
        piexif.GPSIFD.GPSLatitude: _deg_to_dms_rational(lat),
        piexif.GPSIFD.GPSLongitudeRef: b"E" if lon >= 0 else b"W",
        piexif.GPSIFD.GPSLongitude: _deg_to_dms_rational(lon),
        piexif.GPSIFD.GPSAltitude: (35, 1),
    }
    exif_bytes = piexif.dump({"GPS": gps_ifd})
    pil_img.save(str(out_path), format="JPEG", quality=92, exif=exif_bytes)


def _draw_aerial_town_scene(flooded: bool, pan_x: int = 0) -> np.ndarray:
    """
    Generate a detailed synthetic aerial flood-zone scene (1280x720) with:
    - Asphalt road corridors & bridge deck
    - Multi-tone building rooftops & walls
    - Cars, bus, rescue boat, and people figures
    - Realistic textured muddy/silty floodwater when flooded=True
    """
    h, w = 720, 1280
    rng = np.random.default_rng(42)

    # Base terrain: muted vegetation & dry soil
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[:, :] = (62, 86, 58)  # BGR muted green-earth
    noise = rng.integers(-14, 15, size=(h, w, 3), dtype=np.int16)
    canvas = np.clip(canvas.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Roads (dark grey asphalt)
    cv2.rectangle(canvas, (0, 310), (w, 405), (72, 74, 78), -1)
    cv2.rectangle(canvas, (580 - pan_x, 0), (685 - pan_x, h), (72, 74, 78), -1)
    # Road lane dashes
    for x in range(20, w, 65):
        cv2.rectangle(canvas, (x, 355), (x + 32, 361), (200, 210, 215), -1)

    # Floodwater expanse when flooded
    if flooded:
        # Realistic muddy silty floodwater polygon covering lower-right and central road
        water_poly1 = np.array(
            [
                [140 - pan_x // 2, 260],
                [560 - pan_x // 2, 240],
                [980 - pan_x // 2, 180],
                [w, 220],
                [w, h],
                [210 - pan_x // 2, h],
                [110 - pan_x // 2, 470],
            ],
            dtype=np.int32,
        )
        water_layer = canvas.copy()
        cv2.fillPoly(water_layer, [water_poly1], (88, 118, 134))  # BGR muddy ochre-brown water
        # Subtle smooth ripples
        for ry in range(210, h, 26):
            cv2.line(water_layer, (180, ry), (w - 40, ry + 6), (98, 128, 144), 2)
        water_layer = cv2.GaussianBlur(water_layer, (7, 7), 0)
        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask, [water_poly1], 255)
        canvas[mask > 0] = cv2.addWeighted(canvas, 0.15, water_layer, 0.85, 0)[mask > 0]

    # Buildings (rooftops + shadow)
    buildings = [
        (110 - pan_x, 70, 260 - pan_x, 200, (130, 145, 175)),
        (320 - pan_x, 60, 490 - pan_x, 210, (165, 172, 182)),
        (760 - pan_x, 70, 960 - pan_x, 215, (140, 155, 185)),
        (160 - pan_x, 455, 340 - pan_x, 610, (150, 160, 175)),
        (770 - pan_x, 440, 980 - pan_x, 620, (125, 142, 168)),
        (1030 - pan_x, 430, 1210 - pan_x, 595, (158, 164, 172)),
    ]
    for x1, y1, x2, y2, col in buildings:
        cv2.rectangle(canvas, (x1 + 8, y1 + 8), (x2 + 8, y2 + 8), (32, 38, 42), -1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), col, -1)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), (90, 95, 105), 2)

    # Cars & Bus
    vehicles = [
        (430 - pan_x, 326, 488 - pan_x, 355, (215, 220, 230)),
        (600 - pan_x, 290, 635 - pan_x, 345, (45, 75, 210)),
        (645 - pan_x, 430, 680 - pan_x, 520, (35, 175, 225)),  # Bus-like
        (830 - pan_x, 330, 895 - pan_x, 362, (195, 200, 210)),
    ]
    for vx1, vy1, vx2, vy2, vcol in vehicles:
        cv2.rectangle(canvas, (vx1, vy1), (vx2, vy2), vcol, -1)
        cv2.rectangle(canvas, (vx1 + 8, vy1 + 5), (vx2 - 8, vy2 - 5), (45, 50, 58), -1)

    # People silhouettes on rooftops & road edge
    people_pts = [
        (815 - pan_x, 125),
        (845 - pan_x, 132),
        (235 - pan_x, 515),
        (260 - pan_x, 525),
        (845 - pan_x, 510),
    ]
    for px, py in people_pts:
        cv2.circle(canvas, (px, py - 10), 6, (235, 210, 185), -1)
        cv2.rectangle(canvas, (px - 6, py - 3), (px + 6, py + 12), (35, 95, 240), -1)

    return canvas


def list_sample_manifests() -> List[Dict[str, Any]]:
    return [
        {
            "id": "sample_drone_video",
            "title": "Sample Flood Drone Video (Georeferenced AOI)",
            "description": "Synthetic aerial drone sweep over inundated urban corridor with before/after context.",
            "filename": "sample_flood_drone.mp4",
            "media_type": "video",
            "source_type": "sample_dataset",
            "latitude": 13.0067,
            "longitude": 80.2206,
            "aoi_radius_m": 1200.0,
        },
        {
            "id": "sample_flood_before_after",
            "title": "Urban Flood Before & After Pair (EXIF GPS)",
            "description": "Paired pre-flood baseline and post-flood scene with embedded EXIF GPS coordinates.",
            "filename": "sample_flood_urban.jpg",
            "before_filename": "sample_before_urban.jpg",
            "media_type": "image",
            "source_type": "sample_dataset",
            "latitude": 13.0067,
            "longitude": 80.2206,
            "aoi_radius_m": 1200.0,
        },
    ]


def ensure_sample_dataset() -> None:
    """Create deterministic offline sample assets if not already present."""
    samples_dir = settings.samples_path
    samples_dir.mkdir(parents=True, exist_ok=True)

    before_path = samples_dir / "sample_before_urban.jpg"
    after_path = samples_dir / "sample_flood_urban.jpg"
    video_path = samples_dir / "sample_flood_drone.mp4"
    manifest_path = samples_dir / "manifest.json"

    if not before_path.exists():
        _save_jpeg_with_exif_gps(_draw_aerial_town_scene(flooded=False), before_path, 13.0067, 80.2206)

    if not after_path.exists():
        _save_jpeg_with_exif_gps(_draw_aerial_town_scene(flooded=True), after_path, 13.0067, 80.2206)

    if not video_path.exists():
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(str(video_path), fourcc, 6.0, (1280, 720))
        for step in range(18):
            frame = _draw_aerial_town_scene(flooded=True, pan_x=step * 4)
            vw.write(frame)
        vw.release()

    if not manifest_path.exists():
        manifest_path.write_text(json.dumps(list_sample_manifests(), indent=2), encoding="utf-8")
