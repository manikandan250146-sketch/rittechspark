from __future__ import annotations

import math
from typing import Any, Dict

from app.agents.base import AgentExecutionResult, BaseDisasterAgent
from app.vision.video_processor import VisionPipelineOutput, process_media_file


class VisionAgent(BaseDisasterAgent):
    name = "Vision Agent"
    step_order = 1
    responsibility = (
        "Executes YOLO/YOLO-World object detection, multi-frame tracking, "
        "OpenCV floodwater segmentation, and before/after change comparison."
    )

    def run(self, context: Dict[str, Any]) -> AgentExecutionResult:
        vision_out: VisionPipelineOutput = process_media_file(
            context["job_id"],
            context["file_path"],
            before_path=context.get("before_path"),
            user_lat=context.get("user_lat"),
            user_lon=context.get("user_lon"),
            aoi_radius_m=context.get("aoi_radius_m", 1200.0),
            location_provenance_override=context.get("location_provenance_override"),
            conf_threshold=context.get("conf_threshold"),
            iou_threshold=context.get("iou_threshold"),
            progress_cb=context.get("progress_cb"),
        )
        context["vision"] = vision_out

        counts = vision_out.unique_object_counts
        evidence = [
            f"Detector model: {vision_out.model_used}",
            f"Unique detections: {counts['total']} total ({counts['person']} person, {counts['vehicle']} vehicle, {counts['building']} building, {counts['road']} road, {counts['bridge']} bridge, {counts['debris']} debris).",
            f"Flood segmentation: {vision_out.flood_coverage_pct:.2f}% frame coverage across {vision_out.water_polygon_count} polygon(s) (confidence {vision_out.segmentation_confidence:.2f}).",
        ]
        if vision_out.before_after_delta_pct is not None:
            evidence.append(
                f"Before/after comparison: floodwater delta {vision_out.before_after_delta_pct:+.2f}%, SSIM={vision_out.before_after_ssim:.3f}."
            )

        return AgentExecutionResult(
            input_summary={
                "filename": context["file_path"].name,
                "media_type": vision_out.media_type,
                "has_before_image": context.get("before_path") is not None,
            },
            output={
                "model_used": vision_out.model_used,
                "resolution": f"{vision_out.image_width}x{vision_out.image_height}",
                "unique_counts": counts,
                "flood_coverage_pct": vision_out.flood_coverage_pct,
                "segmentation_confidence": vision_out.segmentation_confidence,
                "before_after_delta_pct": vision_out.before_after_delta_pct,
                "annotated_filename": vision_out.annotated_filename,
            },
            evidence=evidence,
            uncertainty_notes=(
                "Raw detections are candidate_detection records; aerial angles or occlusion can reduce recall, "
                "and optical water masks may include dark shadows."
            ),
        )


class FloodAssessmentAgent(BaseDisasterAgent):
    name = "Flood Assessment Agent"
    step_order = 3
    responsibility = (
        "Computes deterministic flood extent, estimated affected area (when georeferenced), "
        "and severity classification from visual segmentation + precipitation context."
    )

    def run(self, context: Dict[str, Any]) -> AgentExecutionResult:
        vision: VisionPipelineOutput = context["vision"]
        weather: Dict[str, Any] = context.get("weather", {})
        lat = context.get("resolved_lat")
        lon = context.get("resolved_lon")
        provenance = context.get("resolved_provenance", "unlocated_pixel_space")
        aoi_radius_m = float(context.get("aoi_radius_m", 1200.0))

        coverage = vision.flood_coverage_pct
        delta = vision.before_after_delta_pct or 0.0
        daily_rain_mm = float(weather.get("daily_precipitation_sum_mm") or 0.0) if weather.get("available") else 0.0

        # Deterministic area estimate only if georeferenced by EXIF or explicit AOI
        is_georef = lat is not None and lon is not None and provenance != "unlocated_pixel_space"
        if is_georef:
            aoi_area_km2 = math.pi * ((aoi_radius_m / 1000.0) ** 2)
            est_area_km2 = round((coverage / 100.0) * aoi_area_km2, 3)
            area_method = f"AOI circular footprint ({aoi_radius_m:.0f}m radius) * {coverage:.1f}% water mask"
        else:
            est_area_km2 = None
            area_method = "Unavailable (unlocated image lacks GPS/scale metadata; coverage reported in % pixels only)"

        # Deterministic severity score (0-100)
        rain_bonus = min(15.0, daily_rain_mm * 0.25)
        delta_bonus = max(0.0, min(15.0, delta * 0.5))
        frag_bonus = min(10.0, vision.water_polygon_count * 1.5)
        severity_score = round(min(100.0, coverage * 1.35 + rain_bonus + delta_bonus + frag_bonus), 1)

        if severity_score >= 70.0:
            severity_level = "CRITICAL"
        elif severity_score >= 45.0:
            severity_level = "HIGH"
        elif severity_score >= 20.0:
            severity_level = "MODERATE"
        else:
            severity_level = "LOW"

        assessment = {
            "flood_coverage_pct": coverage,
            "estimated_affected_area_km2": est_area_km2,
            "area_estimation_method": area_method,
            "severity_score": severity_score,
            "severity_level": severity_level,
            "rain_bonus": round(rain_bonus, 2),
        }
        context["flood_assessment"] = assessment

        evidence = [
            f"Severity formula: min(100, coverage({coverage:.1f}%)*1.35 + rain_bonus({rain_bonus:.1f}) + delta_bonus({delta_bonus:.1f}) + polygon_factor({frag_bonus:.1f})) = {severity_score}.",
            f"Classified severity level: {severity_level}.",
            f"Area estimation: {est_area_km2} km² ({area_method})" if est_area_km2 is not None else area_method,
        ]
        if weather.get("available"):
            evidence.append(
                f"Live Open-Meteo daily precipitation: {daily_rain_mm} mm (observed {weather.get('observed_at')})."
            )

        return AgentExecutionResult(
            input_summary={
                "flood_coverage_pct": coverage,
                "water_polygons": vision.water_polygon_count,
                "weather_source": weather.get("source_type", "not_configured"),
            },
            output=assessment,
            evidence=evidence,
            uncertainty_notes=(
                "Flood depth cannot be measured directly from 2D optical imagery; severity represents surface inundation extent and visual proxy risk."
            ),
        )


class GeospatialAgent(BaseDisasterAgent):
    name = "Geospatial Agent"
    step_order = 2
    responsibility = (
        "Validates EXIF/AOI coordinate provenance, retrieves OpenStreetMap roads/hospitals/shelters "
        "and live weather when coordinates exist, without ever fabricating GPS."
    )

    def run(self, context: Dict[str, Any]) -> AgentExecutionResult:
        from app.integrations.openstreetmap import fetch_osm_context
        from app.integrations.weather import fetch_weather_context

        vision: VisionPipelineOutput = context["vision"]
        lat = context.get("resolved_lat")
        lon = context.get("resolved_lon")
        provenance = context.get("resolved_provenance", "unlocated_pixel_space")
        radius_m = float(context.get("aoi_radius_m", 1200.0))
        prefer_sample = bool(context.get("is_sample", False))

        osm = fetch_osm_context(lat, lon, radius_m=radius_m, prefer_sample=prefer_sample)
        weather = fetch_weather_context(lat, lon)
        context["osm"] = osm
        context["weather"] = weather

        facilities = osm.get("facilities", [])
        hospitals = [f for f in facilities if f.get("kind") == "hospital"]
        shelters = [f for f in facilities if f.get("kind") == "shelter"]

        evidence = [
            f"Location provenance: {provenance}" + (f" ({lat}, {lon})" if lat is not None else " (no coordinates)"),
            f"OSM road network source: {osm.get('source_type')} ({len(osm.get('roads', []))} road segments).",
            f"Nearby emergency facilities: {len(hospitals)} hospital/clinic(s), {len(shelters)} shelter(s).",
            f"Weather context source: {weather.get('source_type')}.",
        ]

        return AgentExecutionResult(
            input_summary={
                "exif_has_gps": vision.exif_metadata.get("has_gps"),
                "provenance": provenance,
                "aoi_radius_m": radius_m,
            },
            output={
                "latitude": lat,
                "longitude": lon,
                "location_provenance": provenance,
                "osm_source_type": osm.get("source_type"),
                "road_segments_count": len(osm.get("roads", [])),
                "hospitals_count": len(hospitals),
                "shelters_count": len(shelters),
                "weather_source_type": weather.get("source_type"),
            },
            evidence=evidence,
            uncertainty_notes=(
                "Image lacked GPS metadata; analysis remains in unlocated pixel space."
                if provenance == "unlocated_pixel_space"
                else f"Geospatial overlays are anchored via '{provenance}' and carry AOI projection approximations."
            ),
        )
