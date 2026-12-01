from __future__ import annotations

import math
import uuid
from typing import Any, Dict, List

from app.agents.base import AgentExecutionResult, BaseDisasterAgent
from app.integrations.openstreetmap import assess_roads_and_compute_routes, evaluate_infrastructure_impact
from app.schemas.models import (
    RescueZonePriority,
    ResourceRecommendation,
    RouteRecommendation,
)
from app.vision.video_processor import VisionPipelineOutput


class InfrastructureAgent(BaseDisasterAgent):
    name = "Infrastructure Agent"
    step_order = 4
    responsibility = (
        "Evaluates visible road/bridge obstruction, flood-road intersections, debris presence, "
        "and potentially affected buildings without overclaiming structural collapse."
    )

    def run(self, context: Dict[str, Any]) -> AgentExecutionResult:
        vision: VisionPipelineOutput = context["vision"]
        osm: Dict[str, Any] = context.get("osm", {})
        lat = context.get("resolved_lat")
        lon = context.get("resolved_lon")
        provenance = context.get("resolved_provenance", "unlocated_pixel_space")

        road_analysis = assess_roads_and_compute_routes(
            lat,
            lon,
            osm,
            vision.flood_geojson,
            vision.flood_coverage_pct,
            provenance,
            road_overrides=context.get("road_overrides"),
        )
        context["road_analysis"] = road_analysis

        infra_impacts = evaluate_infrastructure_impact(
            context["job_id"],
            osm.get("facilities", []),
            vision.flood_geojson,
            osm.get("source_type", "simulated_fallback"),
            provenance,
        )
        context["infrastructure_impacts"] = infra_impacts
        exposed_facs = sum(1 for i in infra_impacts if i.impact_status in ("intersecting_flood", "near_flood_zone"))

        counts = vision.unique_object_counts
        debris_count = counts.get("debris", 0)
        buildings_near_water = vision.building_proximity_count
        total_buildings = counts.get("building", 0)

        # Combine OSM intersected blocked roads + visual debris/road overlap proxy
        osm_blocked = road_analysis["blocked_roads_count"]
        visual_road_blocked = 1 if (vision.road_overlap_pct >= 30.0 or debris_count >= 2) else 0
        total_blocked_roads = osm_blocked + visual_road_blocked

        infra_summary = {
            "blocked_roads_count": total_blocked_roads,
            "osm_blocked_roads": osm_blocked,
            "osm_caution_roads": road_analysis["caution_roads_count"],
            "osm_accessible_roads": road_analysis["accessible_roads_count"],
            "visual_road_overlap_pct": vision.road_overlap_pct,
            "debris_detections": debris_count,
            "potentially_affected_buildings": max(buildings_near_water, int(round(total_buildings * (vision.flood_coverage_pct / 100.0)))),
            "total_buildings_detected": total_buildings,
            "bridges_detected": counts.get("bridge", 0),
            "critical_facilities_exposed": exposed_facs,
            "critical_facilities_total": len(infra_impacts),
        }
        context["infrastructure"] = infra_summary

        evidence = [
            f"Road-flood GeoJSON analysis: {osm_blocked} blocked, {road_analysis['caution_roads_count']} caution, {road_analysis['accessible_roads_count']} accessible.",
            f"Visual road/bridge flood overlap: {vision.road_overlap_pct:.1f}%; debris detections: {debris_count}.",
            f"Buildings detected: {total_buildings} total, {infra_summary['potentially_affected_buildings']} potentially exposed near floodwater.",
        ]

        return AgentExecutionResult(
            input_summary={
                "road_segments_evaluated": len(osm.get("roads", [])),
                "building_detections": total_buildings,
                "debris_detections": debris_count,
            },
            output=infra_summary,
            evidence=evidence,
            uncertainty_notes=(
                "Building impact reflects floodwater proximity only (not confirmed structural damage); "
                "visual road blockage requires on-ground verification."
            ),
        )


class RiskAssessmentAgent(BaseDisasterAgent):
    name = "Risk Assessment Agent"
    step_order = 5
    responsibility = (
        "Partitions the scene into spatial assessment sectors, calculates deterministic Rescue Priority Scores (0-100), "
        "and highlights potential isolation risks."
    )

    def run(self, context: Dict[str, Any]) -> AgentExecutionResult:
        vision: VisionPipelineOutput = context["vision"]
        flood: Dict[str, Any] = context["flood_assessment"]
        infra: Dict[str, Any] = context["infrastructure"]
        lat = context.get("resolved_lat")
        lon = context.get("resolved_lon")
        provenance = context.get("resolved_provenance", "unlocated_pixel_space")
        aoi_radius_m = float(context.get("aoi_radius_m", 1200.0))

        w = max(1, vision.image_width)
        h = max(1, vision.image_height)

        # Partition image space into 2x2 assessment sectors (NW, NE, SW, SE)
        sectors = [
            ("Sector NW", 0, 0, w / 2, h / 2, +0.35, -0.35),
            ("Sector NE", w / 2, 0, w, h / 2, +0.35, +0.35),
            ("Sector SW", 0, h / 2, w / 2, h, -0.35, -0.35),
            ("Sector SE", w / 2, h / 2, w, h, -0.35, +0.35),
        ]

        # Deduplicate detections by track_id for video counts per sector
        zones: List[RescueZonePriority] = []
        is_georef = lat is not None and lon is not None and provenance != "unlocated_pixel_space"
        lat_deg_per_m = 1.0 / 111320.0
        lon_deg_per_m = 1.0 / (111320.0 * max(0.15, math.cos(math.radians(lat or 0.0))))

        for label, sx1, sy1, sx2, sy2, dy_frac, dx_frac in sectors:
            sec_dets = []
            seen_tracks = set()
            for d in vision.detections:
                cx = (d.bbox[0] + d.bbox[2]) / 2.0
                cy = (d.bbox[1] + d.bbox[3]) / 2.0
                if sx1 <= cx <= sx2 and sy1 <= cy <= sy2:
                    if vision.media_type == "video" and d.track_id is not None:
                        key = (d.category, d.track_id)
                        if key in seen_tracks:
                            continue
                        seen_tracks.add(key)
                    sec_dets.append(d)

            people = sum(1 for d in sec_dets if d.category == "person")
            people_near = sum(1 for d in sec_dets if d.category == "person" and d.near_floodwater)
            buildings = sum(1 for d in sec_dets if d.category == "building")
            buildings_near = sum(1 for d in sec_dets if d.category == "building" and d.near_floodwater)
            vehicles = sum(1 for d in sec_dets if d.category == "vehicle")
            vehicles_near = sum(1 for d in sec_dets if d.category == "vehicle" and d.near_floodwater)
            blocked_share = max(0, round(infra["blocked_roads_count"] / 2)) if (people_near > 0 or buildings_near > 0 or flood["flood_coverage_pct"] > 20) else 0

            # Deterministic multi-factor score
            raw_score = (
                people_near * 20.0
                + (people - people_near) * 8.0
                + buildings_near * 9.0
                + vehicles_near * 7.0
                + blocked_share * 12.0
                + flood["flood_coverage_pct"] * 0.48
            )
            score = round(min(100.0, raw_score), 1)
            if score >= 75.0:
                level = "CRITICAL"
            elif score >= 50.0:
                level = "HIGH"
            elif score >= 25.0:
                level = "MEDIUM"
            else:
                level = "LOW"

            z_lat = round(lat + dy_frac * aoi_radius_m * lat_deg_per_m, 6) if is_georef else None
            z_lon = round(lon + dx_frac * aoi_radius_m * lon_deg_per_m, 6) if is_georef else None

            zones.append(
                RescueZonePriority(
                    id=f"zone-{uuid.uuid4().hex[:8]}",
                    job_id=context["job_id"],
                    zone_label=label,
                    priority_score=score,
                    priority_level=level,  # type: ignore[arg-type]
                    people_detected_estimate=people,
                    potentially_affected_buildings=max(buildings_near, buildings if flood["flood_coverage_pct"] > 25 else 0),
                    vehicles_detected=vehicles,
                    blocked_roads_count=blocked_share,
                    flood_coverage_pct=flood["flood_coverage_pct"],
                    latitude=z_lat,
                    longitude=z_lon,
                    location_provenance=provenance,  # type: ignore[arg-type]
                    evidence=[
                        f"Detected {people} individual(s) ({people_near} near floodwater), {vehicles} vehicle(s), {buildings} building(s) in {label}.",
                        f"Score = min(100, 20*{people_near} + 8*{people - people_near} + 9*{buildings_near} + 7*{vehicles_near} + 12*{blocked_share} + 0.48*{flood['flood_coverage_pct']:.1f}) = {score}.",
                    ],
                    uncertainty_note=(
                        "Counts are candidate AI detections (NOT verified casualties); sector coordinates are AOI projections."
                        if is_georef
                        else "Unlocated pixel-space sector; coordinates unavailable without EXIF GPS or AOI."
                    ),
                    verification_status="pending_review",
                )
            )

        zones.sort(key=lambda z: z.priority_score, reverse=True)
        context["rescue_zones"] = zones
        high_prio = [z for z in zones if z.priority_level in ("HIGH", "CRITICAL")]

        return AgentExecutionResult(
            input_summary={
                "severity_score": flood["severity_score"],
                "total_detections": len(vision.detections),
                "blocked_roads": infra["blocked_roads_count"],
            },
            output={
                "zones_evaluated": len(zones),
                "high_priority_zones_count": len(high_prio),
                "top_zone": zones[0].zone_label if zones else None,
                "top_priority_score": zones[0].priority_score if zones else 0.0,
            },
            evidence=[
                f"Evaluated {len(zones)} spatial sectors; {len(high_prio)} classified HIGH/CRITICAL priority.",
                f"Top priority: {zones[0].zone_label} (score {zones[0].priority_score}, {zones[0].priority_level})." if zones else "No sectors.",
            ],
            uncertainty_notes=(
                "Priority scores require human operator verification before field tasking; no automated dispatch occurs."
            ),
        )


class RescuePlanningAgent(BaseDisasterAgent):
    name = "Rescue Planning Agent"
    step_order = 6
    responsibility = (
        "Generates accessible vs blocked evacuation/rescue route recommendations, "
        "nearby hospital/shelter pairings, and human-verification gates."
    )

    def run(self, context: Dict[str, Any]) -> AgentExecutionResult:
        road_analysis: Dict[str, Any] = context.get("road_analysis", {})
        provenance = context.get("resolved_provenance", "unlocated_pixel_space")
        raw_routes = road_analysis.get("routes", [])

        routes: List[RouteRecommendation] = []
        if provenance == "unlocated_pixel_space" or not raw_routes:
            routes.append(
                RouteRecommendation(
                    id=f"rte-{uuid.uuid4().hex[:8]}",
                    job_id=context["job_id"],
                    route_name="Conceptual Field Verification Protocol (Unlocated Media)",
                    origin_label="Unlocated Incident Frame",
                    destination_label="Nearest Field Staging Point (Requires GPS)",
                    distance_km=0.0,
                    status="unlocated_conceptual",
                    safety_score=50.0,
                    path_geojson={},
                    evidence=[
                        "Uploaded image/video lacks EXIF GPS or user-supplied AOI coordinates.",
                        "FLOODGUARD AI refuses to fabricate synthetic GPS routes.",
                    ],
                    uncertainty_note="Supply AOI latitude/longitude in Analysis or Disaster Map to compute real road routes.",
                )
            )
        else:
            for rr in raw_routes:
                routes.append(
                    RouteRecommendation(
                        id=f"rte-{uuid.uuid4().hex[:8]}",
                        job_id=context["job_id"],
                        route_name=rr["route_name"],
                        origin_label=rr["origin_label"],
                        destination_label=rr["destination_label"],
                        distance_km=rr["distance_km"],
                        status=rr["status"],  # type: ignore[arg-type]
                        safety_score=rr["safety_score"],
                        path_geojson=rr["path_geojson"],
                        evidence=rr["evidence"],
                        uncertainty_note=rr["uncertainty_note"],
                    )
                )

        context["routes"] = routes
        accessible = [r for r in routes if r.status == "accessible"]

        return AgentExecutionResult(
            input_summary={
                "provenance": provenance,
                "facilities_found": len(road_analysis.get("facilities", [])),
            },
            output={
                "routes_generated": len(routes),
                "accessible_routes": len(accessible),
                "best_route": routes[0].route_name if routes else None,
                "auto_dispatch": False,
            },
            evidence=[
                f"Computed {len(routes)} candidate corridor(s); {len(accessible)} marked accessible.",
                "Human-in-the-loop approval gate enforced (auto_dispatch=False).",
            ],
            uncertainty_notes=(
                "Route safety assumes surface road geometry matches current flood mask; verify bridge load and water velocity locally."
            ),
        )


class ResourceAllocationAgent(BaseDisasterAgent):
    name = "Resource Allocation Agent"
    step_order = 7
    responsibility = (
        "Deterministically estimates rescue boats, high-clearance vehicles, medical triage kits, "
        "recon drones, and emergency shelter slots with baseline gap analysis."
    )

    def run(self, context: Dict[str, Any]) -> AgentExecutionResult:
        vision: VisionPipelineOutput = context["vision"]
        flood: Dict[str, Any] = context["flood_assessment"]
        infra: Dict[str, Any] = context["infrastructure"]
        zones: List[RescueZonePriority] = context.get("rescue_zones", [])

        people_est = vision.unique_object_counts.get("person", 0)
        high_zones = sum(1 for z in zones if z.priority_level in ("HIGH", "CRITICAL"))
        coverage = flood["flood_coverage_pct"]
        blocked = infra["blocked_roads_count"]

        specs = [
            (
                "Inflatable Rescue Boats",
                max(1, math.ceil(people_est / 4) + (2 if coverage >= 35 else 1 if coverage >= 15 else 0)),
                2,
                "vessels",
                "Scaled to detected individuals near water and surface inundation percentage.",
            ),
            (
                "High-Clearance / Amphibious Vehicles",
                max(1, high_zones + (1 if blocked > 0 else 0)),
                2,
                "vehicles",
                "Scaled to high-priority sectors and blocked arterial corridors.",
            ),
            (
                "Emergency Medical & Trauma Kits",
                max(2, people_est + high_zones * 2),
                6,
                "kits",
                "Preventive triage readiness based on detected person count (not confirmed injuries).",
            ),
            (
                "Reconnaissance & Thermal Drones",
                max(1, 1 + (1 if coverage >= 25 else 0) + (1 if blocked >= 2 else 0)),
                1,
                "units",
                "Needed to verify potentially isolated structures and blind-spot corridors.",
            ),
            (
                "Temporary Shelter Capacity",
                max(10, people_est * 2 + infra["potentially_affected_buildings"] * 4),
                20,
                "beds",
                "Estimated from potentially exposed buildings and detected persons.",
            ),
        ]

        resources: List[ResourceRecommendation] = []
        for r_type, rec_qty, baseline, unit, rationale in specs:
            gap = max(0, rec_qty - baseline)
            resources.append(
                ResourceRecommendation(
                    id=f"res-{uuid.uuid4().hex[:8]}",
                    job_id=context["job_id"],
                    resource_type=r_type,
                    recommended_qty=rec_qty,
                    available_baseline=baseline,
                    gap_qty=gap,
                    unit=unit,
                    rationale=rationale,
                    evidence=[
                        f"Inputs: people_detected_estimate={people_est}, high_priority_zones={high_zones}, flood_coverage={coverage:.1f}%, blocked_roads={blocked}.",
                        f"Baseline depot assumed {baseline} {unit}; shortfall gap = {gap} {unit}.",
                    ],
                    uncertainty_note=(
                        "Assumes baseline staging inventory; operator must confirm local depot stock before mobilization."
                    ),
                    approval_status="pending_review",
                )
            )

        context["resources"] = resources
        total_gap = sum(r.gap_qty for r in resources)

        return AgentExecutionResult(
            input_summary={
                "people_detected_estimate": people_est,
                "high_priority_zones": high_zones,
                "blocked_roads": blocked,
            },
            output={
                "resource_lines": len(resources),
                "total_shortfall_units": total_gap,
            },
            evidence=[
                f"Prepared {len(resources)} resource allocation lines with deterministic gap calculation.",
                f"Total resource shortfall across categories: {total_gap} units.",
            ],
            uncertainty_notes="Resource quantities reflect precautionary AI estimates pending human logistics sign-off.",
        )


class ReportGenerationAgent(BaseDisasterAgent):
    name = "Report Generation Agent"
    step_order = 8
    responsibility = (
        "Compiles complete assessment findings, model provenance, uncertainty statements, "
        "and downloadable PDF/CSV/GeoJSON artifact links."
    )

    def run(self, context: Dict[str, Any]) -> AgentExecutionResult:
        vision: VisionPipelineOutput = context["vision"]
        flood: Dict[str, Any] = context["flood_assessment"]
        provenance = context.get("resolved_provenance", "unlocated_pixel_space")

        manifest = {
            "report_ready": True,
            "available_formats": ["pdf", "csv", "geojson", "annotated_media"],
            "location_provenance": provenance,
            "model_used": vision.model_used,
            "severity_level": flood["severity_level"],
            "limitations_included": True,
        }
        context["report_manifest"] = manifest

        return AgentExecutionResult(
            input_summary={
                "job_id": context["job_id"],
                "severity_level": flood["severity_level"],
                "detections_count": len(vision.detections),
            },
            output=manifest,
            evidence=[
                "Compiled PDF assessment briefing, CSV detections table, GeoJSON spatial layer, and annotated media links.",
                "Included explicit provenance tags, model confidence thresholds, and operational limitations.",
            ],
            uncertainty_notes="Reports reflect snapshot inference at processing timestamp and require operator review.",
        )
