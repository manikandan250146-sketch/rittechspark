from __future__ import annotations

import csv
import io
import json
from typing import Any, Dict, List

from app.schemas.models import (
    AnalysisJobSummary,
    DetectionRecord,
    FloodMetrics,
    RescueZonePriority,
    RouteRecommendation,
)


def build_detections_csv(
    job: AnalysisJobSummary,
    detections: List[DetectionRecord],
) -> str:
    """Export all detections with timestamps, provenance, confidence, and verification state."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "job_id",
            "source_filename",
            "model_used",
            "location_provenance",
            "latitude",
            "longitude",
            "detection_id",
            "frame_index",
            "timestamp_sec",
            "track_id",
            "class_name",
            "category",
            "confidence",
            "bbox_x1",
            "bbox_y1",
            "bbox_x2",
            "bbox_y2",
            "near_floodwater",
            "verification_status",
            "operator_notes",
        ]
    )
    for d in detections:
        writer.writerow(
            [
                job.id,
                job.filename,
                job.model_used,
                job.location_provenance,
                job.latitude if job.latitude is not None else "",
                job.longitude if job.longitude is not None else "",
                d.id,
                d.frame_index,
                d.timestamp_sec,
                d.track_id if d.track_id is not None else "",
                d.class_name,
                d.category,
                d.confidence,
                d.bbox[0],
                d.bbox[1],
                d.bbox[2],
                d.bbox[3],
                d.near_floodwater,
                d.verification_status,
                d.operator_notes,
            ]
        )
    return buf.getvalue()


def build_geojson_bundle(
    job: AnalysisJobSummary,
    metrics: FloodMetrics | None,
    zones: List[RescueZonePriority],
    routes: List[RouteRecommendation],
) -> Dict[str, Any]:
    """Assemble GeoJSON FeatureCollection with flood zones, roads, facilities, rescue sectors, and routes."""
    features: List[Dict[str, Any]] = []

    if metrics and metrics.flood_geojson:
        for feat in metrics.flood_geojson.get("features", []):
            props = dict(feat.get("properties", {}))
            props["layer"] = "flood_extent"
            features.append({"type": "Feature", "properties": props, "geometry": feat["geometry"]})

    road_fc = job.summary.get("road_geojson") or {}
    for feat in road_fc.get("features", []):
        props = dict(feat.get("properties", {}))
        props["layer"] = "road_network"
        features.append({"type": "Feature", "properties": props, "geometry": feat["geometry"]})

    for fac in job.summary.get("facilities", []):
        if fac.get("lat") is not None and fac.get("lon") is not None:
            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "layer": "emergency_facility",
                        "name": fac.get("name"),
                        "kind": fac.get("kind"),
                    },
                    "geometry": {
                        "type": "Point",
                        "coordinates": [fac["lon"], fac["lat"]],
                    },
                }
            )

    for z in zones:
        if z.latitude is not None and z.longitude is not None:
            features.append(
                {
                    "type": "Feature",
                    "properties": {
                        "layer": "rescue_priority_zone",
                        "zone_label": z.zone_label,
                        "priority_score": z.priority_score,
                        "priority_level": z.priority_level,
                        "people_detected_estimate": z.people_detected_estimate,
                        "potentially_affected_buildings": z.potentially_affected_buildings,
                        "verification_status": z.verification_status,
                        "location_provenance": z.location_provenance,
                    },
                    "geometry": {
                        "type": "Point",
                        "coordinates": [z.longitude, z.latitude],
                    },
                }
            )

    for rt in routes:
        if rt.path_geojson and rt.path_geojson.get("geometry"):
            props = dict(rt.path_geojson.get("properties", {}))
            props.update(
                {
                    "layer": "rescue_route",
                    "route_name": rt.route_name,
                    "distance_km": rt.distance_km,
                    "safety_score": rt.safety_score,
                    "status": rt.status,
                }
            )
            features.append(
                {
                    "type": "Feature",
                    "properties": props,
                    "geometry": rt.path_geojson["geometry"],
                }
            )

    return {
        "type": "FeatureCollection",
        "properties": {
            "job_id": job.id,
            "generated_at": job.updated_at,
            "input_source": job.filename,
            "source_type": job.source_type,
            "location_provenance": job.location_provenance,
            "model_used": job.model_used,
            "disclaimer": "AI-assisted disaster assessment; coordinates are approximate unless EXIF GPS verified.",
        },
        "features": features,
    }
