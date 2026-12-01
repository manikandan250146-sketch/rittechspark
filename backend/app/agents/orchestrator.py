from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from app.agents.stage1_agents import FloodAssessmentAgent, GeospatialAgent, VisionAgent
from app.agents.stage2_agents import (
    InfrastructureAgent,
    ReportGenerationAgent,
    RescuePlanningAgent,
    ResourceAllocationAgent,
    RiskAssessmentAgent,
)
from app.config import logger
from app.db.repository import FloodGuardRepository
from app.integrations.openstreetmap import assess_roads_and_compute_routes, fetch_osm_context
from app.modules.cross_source import evaluate_cross_source_consistency
from app.modules.survivor_tracker import build_survivor_tracks
from app.schemas.models import AgentStepLog, FloodMetrics, RouteRecommendation
from app.vision.exif_geo import extract_exif_metadata, resolve_location_provenance
from app.vision.video_processor import VisionPipelineOutput


class DisasterOrchestrator:
    """
    Central coordinator executing the 8 specialized disaster intelligence agents
    in a causal DAG and persisting full execution traces to SQLite.
    """

    def __init__(self, repo: Optional[FloodGuardRepository] = None) -> None:
        self.repo = repo or FloodGuardRepository()
        self.agents = [
            VisionAgent(),
            GeospatialAgent(),
            FloodAssessmentAgent(),
            InfrastructureAgent(),
            RiskAssessmentAgent(),
            RescuePlanningAgent(),
            ResourceAllocationAgent(),
            ReportGenerationAgent(),
        ]

    def run_pipeline(
        self,
        *,
        job_id: str,
        file_path: Path,
        before_path: Optional[Path] = None,
        user_lat: Optional[float] = None,
        user_lon: Optional[float] = None,
        aoi_radius_m: float = 1200.0,
        is_sample: bool = False,
        conf_threshold: Optional[float] = None,
        iou_threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run full 8-agent assessment pipeline for an uploaded or sample flood job."""

        def progress_cb(pct: int, stage: str) -> None:
            self.repo.update_job_status(job_id, status="processing", progress_pct=pct, current_stage=stage)

        try:
            progress_cb(8, "Extracting metadata and resolving location provenance")
            exif = extract_exif_metadata(file_path)
            resolved_lat, resolved_lon, resolved_prov = resolve_location_provenance(
                exif.get("latitude"),
                exif.get("longitude"),
                user_lat,
                user_lon,
                is_sample=is_sample,
            )

            self.repo.update_job_status(
                job_id,
                location_provenance=resolved_prov,
                latitude=resolved_lat,
                longitude=resolved_lon,
            )

            context: Dict[str, Any] = {
                "job_id": job_id,
                "file_path": file_path,
                "before_path": before_path,
                "user_lat": user_lat,
                "user_lon": user_lon,
                "resolved_lat": resolved_lat,
                "resolved_lon": resolved_lon,
                "resolved_provenance": resolved_prov,
                "location_provenance_override": resolved_prov,
                "aoi_radius_m": aoi_radius_m,
                "is_sample": is_sample,
                "conf_threshold": conf_threshold,
                "iou_threshold": iou_threshold,
                "road_overrides": self.repo.list_road_overrides(job_id),
                "progress_cb": progress_cb,
            }

            agent_logs: List[AgentStepLog] = []
            for idx, agent in enumerate(self.agents):
                pct = 15 + int(((idx + 1) / len(self.agents)) * 78)
                progress_cb(pct, f"Executing {agent.name}")
                _, log = agent.execute_with_trace(job_id, context)
                agent_logs.append(log)

            vision: VisionPipelineOutput = context["vision"]
            flood_assess: Dict[str, Any] = context["flood_assessment"]
            infra: Dict[str, Any] = context["infrastructure"]
            road_analysis: Dict[str, Any] = context["road_analysis"]
            osm: Dict[str, Any] = context["osm"]
            weather: Dict[str, Any] = context["weather"]
            zones = context["rescue_zones"]
            routes = context["routes"]
            resources = context["resources"]
            infra_impacts = context.get("infrastructure_impacts", [])

            survivor_tracks = build_survivor_tracks(
                job_id,
                vision.detections,
                img_width=vision.image_width,
                img_height=vision.image_height,
                latitude=resolved_lat,
                longitude=resolved_lon,
                aoi_radius_m=aoi_radius_m,
                location_provenance=resolved_prov,
                media_type=vision.media_type,
            )

            cross_source = evaluate_cross_source_consistency(
                job_id=job_id,
                flood_coverage_pct=vision.flood_coverage_pct,
                segmentation_confidence=vision.segmentation_confidence,
                location_provenance=resolved_prov,
                osm_source_type=osm.get("source_type", "not_configured"),
                road_overlap_pct=vision.road_overlap_pct,
                blocked_roads_count=infra["blocked_roads_count"],
                weather=weather,
                media_type=vision.media_type,
                has_before_after=before_path is not None,
            )

            metrics = FloodMetrics(
                job_id=job_id,
                flood_coverage_pct=vision.flood_coverage_pct,
                estimated_affected_area_km2=flood_assess["estimated_affected_area_km2"],
                area_estimation_method=flood_assess["area_estimation_method"],
                severity_score=flood_assess["severity_score"],
                severity_level=flood_assess["severity_level"],
                water_polygon_count=vision.water_polygon_count,
                road_overlap_pct=vision.road_overlap_pct,
                building_proximity_count=infra["potentially_affected_buildings"],
                before_after_delta_pct=vision.before_after_delta_pct,
                frame_trend=vision.frame_trend,
                flood_geojson=vision.flood_geojson,
            )

            self.repo.replace_detections(job_id, vision.detections)
            self.repo.save_flood_metrics(metrics)
            self.repo.replace_agent_runs(job_id, agent_logs)
            self.repo.replace_rescue_zones(job_id, zones)
            self.repo.replace_routes(job_id, routes)
            self.repo.replace_resources(job_id, resources)
            self.repo.replace_survivor_tracks(job_id, survivor_tracks)
            self.repo.replace_infrastructure_impacts(job_id, infra_impacts)
            self.repo.replace_cross_source_checks(job_id, cross_source)

            summary = {
                "unique_object_counts": vision.unique_object_counts,
                "flood_coverage_pct": vision.flood_coverage_pct,
                "estimated_affected_area_km2": flood_assess["estimated_affected_area_km2"],
                "severity_score": flood_assess["severity_score"],
                "severity_level": flood_assess["severity_level"],
                "potentially_affected_buildings": infra["potentially_affected_buildings"],
                "people_detected_estimate": vision.unique_object_counts.get("person", 0),
                "blocked_roads_count": infra["blocked_roads_count"],
                "critical_facilities_exposed": infra.get("critical_facilities_exposed", 0),
                "survivor_tracks_count": len(survivor_tracks),
                "cross_source_conflicts": sum(
                    1 for c in cross_source if c.status != "consistent"
                ),
                "high_priority_zones_count": sum(
                    1 for z in zones if z.priority_level in ("HIGH", "CRITICAL")
                ),
                "osm_source_type": osm.get("source_type"),
                "weather": weather,
                "road_geojson": road_analysis.get("road_geojson", {}),
                "facilities": road_analysis.get("facilities", []),
                "before_after_ssim": vision.before_after_ssim,
                "before_after_new_inundation_pct": vision.before_after_new_inundation_pct,
                "before_after_receded_pct": vision.before_after_receded_pct,
                "segmentation_confidence": vision.segmentation_confidence,
            }

            self.repo.update_job_status(
                job_id,
                status="completed",
                progress_pct=100,
                current_stage="Assessment completed",
                model_used=vision.model_used,
                annotated_url=f"/outputs/{vision.annotated_filename}",
                before_after_url=(
                    f"/outputs/{vision.before_after_filename}" if vision.before_after_filename else None
                ),
                summary=summary,
            )
            logger.info("Pipeline completed for job %s (%s)", job_id, flood_assess["severity_level"])
            return summary

        except Exception as exc:
            logger.exception("Pipeline failed for job %s: %s", job_id, exc)
            self.repo.update_job_status(
                job_id,
                status="failed",
                progress_pct=100,
                current_stage="Failed",
                error_message=str(exc),
            )
            raise

    def replan_routes(self, job_id: str) -> Dict[str, Any]:
        """Dynamically recalculate rescue routes excluding operator-verified blocked roads."""
        import uuid

        job = self.repo.get_job(job_id)
        metrics = self.repo.get_flood_metrics(job_id)
        if not job or not metrics:
            raise ValueError("Completed job and metrics required for route replanning.")

        osm = fetch_osm_context(
            job.latitude,
            job.longitude,
            radius_m=job.aoi_radius_m,
            prefer_sample=(job.source_type == "sample_dataset"),
        )
        overrides = self.repo.list_road_overrides(job_id)
        road_analysis = assess_roads_and_compute_routes(
            job.latitude,
            job.longitude,
            osm,
            metrics.flood_geojson,
            metrics.flood_coverage_pct,
            job.location_provenance,
            road_overrides=overrides,
        )

        new_routes: List[RouteRecommendation] = []
        for rr in road_analysis.get("routes", []):
            new_routes.append(
                RouteRecommendation(
                    id=f"rte-{uuid.uuid4().hex[:8]}",
                    job_id=job_id,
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

        if new_routes:
            self.repo.replace_routes(job_id, new_routes)

        updated_summary = dict(job.summary)
        updated_summary["road_geojson"] = road_analysis.get("road_geojson", {})
        updated_summary["blocked_roads_count"] = road_analysis.get("blocked_roads_count", 0)
        self.repo.update_job_status(job_id, summary=updated_summary)
        return {
            "routes": [r.model_dump() for r in new_routes],
            "road_geojson": updated_summary["road_geojson"],
            "blocked_roads_count": updated_summary["blocked_roads_count"],
        }
