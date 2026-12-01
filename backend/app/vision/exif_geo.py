from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from PIL import ExifTags, Image

from app.schemas.models import LocationProvenance


def _rational_to_float(val: Any) -> float:
    try:
        if isinstance(val, tuple) and len(val) == 2:
            num, den = val
            return float(num) / float(den) if den else 0.0
        return float(val)
    except (TypeError, ValueError, ZeroDivisionError):
        return 0.0


def _dms_to_decimal(dms: Any, ref: str) -> Optional[float]:
    if not dms or len(dms) < 3:
        return None
    deg = _rational_to_float(dms[0])
    minutes = _rational_to_float(dms[1])
    seconds = _rational_to_float(dms[2])
    decimal = deg + minutes / 60.0 + seconds / 3600.0
    if ref in ("S", "W"):
        decimal = -abs(decimal)
    return round(decimal, 6)


def extract_exif_metadata(file_path: Path) -> Dict[str, Any]:
    """
    Extract genuine EXIF GPS coordinates and capture metadata from an image.
    Never invents GPS coordinates; returns None when absent.
    """
    result: Dict[str, Any] = {
        "latitude": None,
        "longitude": None,
        "altitude_m": None,
        "captured_at": None,
        "camera_model": None,
        "width": None,
        "height": None,
        "has_gps": False,
        "location_provenance": "unlocated_pixel_space",
    }

    suffix = file_path.suffix.lower()
    if suffix not in {".jpg", ".jpeg", ".png", ".tif", ".tiff"}:
        return result

    try:
        with Image.open(file_path) as img:
            result["width"], result["height"] = img.size
            exif_data = img.getexif()
            if not exif_data:
                return result

            decoded: Dict[str, Any] = {}
            for tag_id, value in exif_data.items():
                tag_name = ExifTags.TAGS.get(tag_id, str(tag_id))
                decoded[tag_name] = value

            result["captured_at"] = decoded.get("DateTimeOriginal") or decoded.get("DateTime")
            result["camera_model"] = decoded.get("Model")

            # Pillow >= 10 exposes GPS IFD via get_ifd(0x8825)
            gps_ifd = {}
            try:
                gps_ifd = exif_data.get_ifd(0x8825) or {}
            except Exception:
                gps_ifd = decoded.get("GPSInfo") or {}

            if isinstance(gps_ifd, dict) and gps_ifd:
                gps_decoded = {
                    ExifTags.GPSTAGS.get(k, str(k)): v for k, v in gps_ifd.items()
                }
                lat = _dms_to_decimal(
                    gps_decoded.get("GPSLatitude"),
                    str(gps_decoded.get("GPSLatitudeRef", "N")),
                )
                lon = _dms_to_decimal(
                    gps_decoded.get("GPSLongitude"),
                    str(gps_decoded.get("GPSLongitudeRef", "E")),
                )
                if lat is not None and lon is not None and (-90 <= lat <= 90) and (-180 <= lon <= 180):
                    if not (lat == 0.0 and lon == 0.0):
                        result["latitude"] = lat
                        result["longitude"] = lon
                        result["has_gps"] = True
                        result["location_provenance"] = "exif_gps"
                if "GPSAltitude" in gps_decoded:
                    result["altitude_m"] = round(_rational_to_float(gps_decoded["GPSAltitude"]), 2)
    except Exception:
        return result

    return result


def resolve_location_provenance(
    exif_lat: Optional[float],
    exif_lon: Optional[float],
    user_lat: Optional[float],
    user_lon: Optional[float],
    is_sample: bool = False,
) -> Tuple[Optional[float], Optional[float], LocationProvenance]:
    """Select verified location strictly from EXIF, explicit user AOI, or sample dataset."""
    if exif_lat is not None and exif_lon is not None:
        return exif_lat, exif_lon, "exif_gps"
    if user_lat is not None and user_lon is not None:
        return round(user_lat, 6), round(user_lon, 6), ("sample_dataset" if is_sample else "user_aoi")
    return None, None, "unlocated_pixel_space"
