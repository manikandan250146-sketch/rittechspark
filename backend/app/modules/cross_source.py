from __future__ import annotations

import uuid
from typing import Any, Dict, List, Optional

from app.config import settings
from app.schemas.models import CrossSourceFinding


def evaluate_cross_source_consistency(
    *,
    job_id: str,
    flood_coverage_pct: float,
    segmentation_confidence: float,
    location_provenance: str,
    osm_source_type: str,
    road_overlap_pct: float,
    blocked_roads_count: int,
    weather: Dict[str, Any],
    media_type: str,
    has_before_after: bool,
) -> List[CrossSourceFinding]:
    """
    Compare uploaded imagery, satellite feed status, rainfall telemetry, and OSM road network
    to identify conflicting, outdated, or incomplete evidence for operator review.
    """
    findings: List[CrossSourceFinding] = []

    # 1. Geolocation completeness check
    if location_provenance == "unlocated_pixel_space":
        findings.append(
            CrossSourceFinding(
                id=f"csv-{uuid.uuid4().hex[:8]}",
                job_id=job_id,
                check_name="Geospatial Metadata Completeness",
                sources_compared=["Uploaded Media EXIF", "Operator AOI Input"],
                status="incomplete_data",
                severity="warning",
                summary="Uploaded media has no EXIF GPS tags and no AOI coordinates were supplied.",
                recommended_action="Supply verified AOI coordinates or upload GPS-tagged drone imagery before field routing.",
                evidence=["location_provenance=unlocated_pixel_space"],
            )
        )
    else:
        findings.append(
            CrossSourceFinding(
                id=f"csv-{uuid.uuid4().hex[:8]}",
                job_id=job_id,
                check_name="Geospatial Metadata Completeness",
                sources_compared=["Media EXIF / AOI", "Spatial Projection"],
                status="consistent",
                severity="info",
                summary=f"Location anchored via '{location_provenance}'.",
                recommended_action="Proceed with standard AOI boundary check.",
                evidence=[f"location_provenance={location_provenance}"],
            )
        )

    # 2. Imagery Flood vs Rainfall Telemetry cross-check
    if weather.get("available"):
        rain_mm = float(weather.get("daily_precipitation_sum_mm") or 0.0)
        if flood_coverage_pct >= 20.0 and rain_mm < 1.0:
            findings.append(
                CrossSourceFinding(
                    id=f"csv-{uuid.uuid4().hex[:8]}",
                    job_id=job_id,
                    check_name="Visual Flood Extent vs Live Rainfall",
                    sources_compared=["OpenCV Flood Mask", "Open-Meteo Daily Precipitation"],
                    status="conflict_detected",
                    severity="warning",
                    summary=(
                        f"High visual flood coverage ({flood_coverage_pct:.1f}%) detected while local daily rainfall is {rain_mm:.1f} mm."
                    ),
                    recommended_action=(
                        "Verify whether flooding is caused by upstream river surge/dam release, or if dark asphalt/shadows caused false water segmentation."
                    ),
                    evidence=[
                        f"flood_coverage_pct={flood_coverage_pct:.2f}%",
                        f"open_meteo_daily_precip_mm={rain_mm:.2f}",
                    ],
                )
            )
        else:
            findings.append(
                CrossSourceFinding(
                    id=f"csv-{uuid.uuid4().hex[:8]}",
                    job_id=job_id,
                    check_name="Visual Flood Extent vs Live Rainfall",
                    sources_compared=["OpenCV Flood Mask", "Open-Meteo Daily Precipitation"],
                    status="consistent",
                    severity="info",
                    summary=f"Imagery flood mask ({flood_coverage_pct:.1f}%) aligns with rainfall telemetry ({rain_mm:.1f} mm).",
                    recommended_action="No meteorology conflict flagged.",
                    evidence=[f"rain_mm={rain_mm:.2f}", f"coverage={flood_coverage_pct:.2f}%"],
                )
            )
    else:
        findings.append(
            CrossSourceFinding(
                id=f"csv-{uuid.uuid4().hex[:8]}",
                job_id=job_id,
                check_name="Rainfall Telemetry Availability",
                sources_compared=["Open-Meteo API"],
                status="incomplete_data",
                severity="warning",
                summary=weather.get("note") or "Live weather API unavailable for cross-check.",
                recommended_action="Check local meteorological bulletins manually.",
                evidence=[f"weather_source={weather.get('source_type', 'not_configured')}"],
            )
        )

    # 3. Road Network Source & Visual Blockage Consistency
    if osm_source_type in ("simulated_fallback", "sample_dataset", "not_configured"):
        findings.append(
            CrossSourceFinding(
                id=f"csv-{uuid.uuid4().hex[:8]}",
                job_id=job_id,
                check_name="Road Topology Provenance",
                sources_compared=["OpenStreetMap Overpass", "Visual Road Overlap"],
                status="incomplete_data" if osm_source_type == "not_configured" else "outdated_or_fallback",
                severity="warning",
                summary=f"Road network currently uses '{osm_source_type}' rather than live Overpass API data.",
                recommended_action="Verify road closures with municipal traffic feeds or mark blocked roads manually in Rescue Replanner.",
                evidence=[
                    f"osm_source_type={osm_source_type}",
                    f"blocked_roads_count={blocked_roads_count}",
                    f"visual_road_overlap_pct={road_overlap_pct:.1f}%",
                ],
            )
        )
    else:
        findings.append(
            CrossSourceFinding(
                id=f"csv-{uuid.uuid4().hex[:8]}",
                job_id=job_id,
                check_name="Road Topology Provenance",
                sources_compared=["OpenStreetMap Overpass Live", "Visual Road Overlap"],
                status="consistent",
                severity="info",
                summary=f"Live OSM road topology fetched and intersected ({blocked_roads_count} blocked segment(s)).",
                recommended_action="Use Dynamic Rescue Replanner if field teams report additional closures.",
                evidence=[f"osm_source_type={osm_source_type}", f"blocked={blocked_roads_count}"],
            )
        )

    # 4. Satellite SAR Cross-Verification Status
    sentinel_configured = bool(settings.sentinel_hub_client_id and settings.sentinel_hub_client_secret)
    if not sentinel_configured:
        findings.append(
            CrossSourceFinding(
                id=f"csv-{uuid.uuid4().hex[:8]}",
                job_id=job_id,
                check_name="Satellite SAR Cross-Check (Sentinel-1)",
                sources_compared=["Optical Media", "Sentinel-1 SAR"],
                status="incomplete_data",
                severity="info",
                summary="Sentinel-1 SAR credentials are not configured; optical segmentation is uncorroborated by radar.",
                recommended_action="Configure Sentinel Hub credentials in .env for all-weather SAR verification.",
                evidence=[
                    f"segmentation_confidence={segmentation_confidence:.2f}",
                    f"has_before_after={has_before_after}",
                    f"media_type={media_type}",
                ],
            )
        )

    return findings
