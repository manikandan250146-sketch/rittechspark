from __future__ import annotations

import math
import uuid
from typing import Dict, List, Optional, Tuple

from app.schemas.models import (
    DetectionRecord,
    LocationProvenance,
    SurvivorTrackRecord,
)


def _pixel_to_approx_gps(
    cx_norm: float,
    cy_norm: float,
    lat: float,
    lon: float,
    aoi_radius_m: float,
) -> Tuple[float, float]:
    """Project normalized [0,1] image centroid to approximate local AOI coordinates."""
    dx = cx_norm - 0.5
    dy = 0.5 - cy_norm
    half_span_m = aoi_radius_m * 0.75
    lat_deg_per_m = 1.0 / 111320.0
    lon_deg_per_m = 1.0 / (111320.0 * max(0.15, math.cos(math.radians(lat))))
    return (
        round(lat + dy * 2.0 * half_span_m * lat_deg_per_m, 6),
        round(lon + dx * 2.0 * half_span_m * lon_deg_per_m, 6),
    )


def build_survivor_tracks(
    job_id: str,
    detections: List[DetectionRecord],
    *,
    img_width: int,
    img_height: int,
    latitude: Optional[float],
    longitude: Optional[float],
    aoi_radius_m: float,
    location_provenance: LocationProvenance,
    media_type: str,
) -> List[SurvivorTrackRecord]:
    """
    Aggregate tracked person/vehicle detections across video frames (or image clusters)
    into Last-Seen records. GPS coordinates are populated ONLY when valid geospatial
    provenance exists — never fabricated for unlocated media.
    """
    is_georef = (
        latitude is not None
        and longitude is not None
        and location_provenance != "unlocated_pixel_space"
    )
    relevant = [d for d in detections if d.category in ("person", "vehicle")]
    if not relevant:
        return []

    grouped: Dict[str, List[DetectionRecord]] = {}
    for idx, d in enumerate(relevant):
        if media_type == "video" and d.track_id is not None:
            key = f"{d.category}_track_{d.track_id}"
        else:
            key = f"{d.category}_obs_{d.frame_index}_{idx}"
        grouped.setdefault(key, []).append(d)

    tracks: List[SurvivorTrackRecord] = []
    for key, obs in grouped.items():
        obs_sorted = sorted(obs, key=lambda x: (x.frame_index, x.timestamp_sec))
        first = obs_sorted[0]
        last = obs_sorted[-1]

        cx = ((last.bbox[0] + last.bbox[2]) / 2.0) / max(1, img_width)
        cy = ((last.bbox[1] + last.bbox[3]) / 2.0) / max(1, img_height)

        t_lat: Optional[float] = None
        t_lon: Optional[float] = None
        if is_georef and latitude is not None and longitude is not None:
            t_lat, t_lon = _pixel_to_approx_gps(cx, cy, latitude, longitude, aoi_radius_m)

        any_flood_prox = any(o.near_floodwater for o in obs_sorted)
        max_conf = max(o.confidence for o in obs_sorted)

        tracks.append(
            SurvivorTrackRecord(
                id=f"trk-{uuid.uuid4().hex[:10]}",
                job_id=job_id,
                track_label=key.replace("_", " ").upper(),
                track_id=last.track_id,
                category=last.category,  # type: ignore[arg-type]
                class_name=last.class_name,
                first_seen_frame=first.frame_index,
                last_seen_frame=last.frame_index,
                first_seen_sec=first.timestamp_sec,
                last_seen_sec=last.timestamp_sec,
                observation_count=len(obs_sorted),
                max_confidence=round(max_conf, 3),
                last_bbox=last.bbox,
                near_floodwater=any_flood_prox,
                latitude=t_lat,
                longitude=t_lon,
                location_provenance=location_provenance,
                verification_status=last.verification_status,
                evidence_note=(
                    f"Observed in {len(obs_sorted)} frame(s) from {first.timestamp_sec}s to {last.timestamp_sec}s; "
                    f"max confidence {int(max_conf * 100)}%. "
                    + (
                        f"Anchored via {location_provenance}."
                        if is_georef
                        else "Unlocated media — pixel coordinates only (no GPS fabricated)."
                    )
                ),
            )
        )

    tracks.sort(key=lambda t: (t.category != "person", not t.near_floodwater, -t.last_seen_sec, -t.max_confidence))
    return tracks
