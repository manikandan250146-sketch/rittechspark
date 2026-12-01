from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.db.database import get_connection
from app.schemas.models import (
    AgentStepLog,
    AnalysisJobSummary,
    CrossSourceFinding,
    DetectionRecord,
    FloodMetrics,
    InfrastructureImpactItem,
    RescueZonePriority,
    ResourceRecommendation,
    RouteRecommendation,
    SurvivorTrackRecord,
    VerificationStatus,
)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class FloodGuardRepository:
    """SQLite persistence repository (structured for straightforward PostGIS migration)."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path

    def create_job(self, job: AnalysisJobSummary) -> AnalysisJobSummary:
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO analysis_jobs (
                    id, created_at, updated_at, filename, media_type, disaster_type,
                    source_type, status, progress_pct, current_stage, error_message,
                    location_provenance, latitude, longitude, aoi_radius_m,
                    model_used, confidence_threshold, before_filename,
                    original_url, annotated_url, before_after_url, summary_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job.id,
                    job.created_at,
                    job.updated_at,
                    job.filename,
                    job.media_type,
                    job.disaster_type,
                    job.source_type,
                    job.status,
                    job.progress_pct,
                    job.current_stage,
                    job.error_message,
                    job.location_provenance,
                    job.latitude,
                    job.longitude,
                    job.aoi_radius_m,
                    job.model_used,
                    job.confidence_threshold,
                    job.before_filename,
                    job.original_url,
                    job.annotated_url,
                    job.before_after_url,
                    json.dumps(job.summary),
                ),
            )
        return job

    def update_job_status(
        self,
        job_id: str,
        *,
        status: Optional[str] = None,
        progress_pct: Optional[int] = None,
        current_stage: Optional[str] = None,
        error_message: Optional[str] = None,
        location_provenance: Optional[str] = None,
        latitude: Optional[float] = None,
        longitude: Optional[float] = None,
        model_used: Optional[str] = None,
        annotated_url: Optional[str] = None,
        before_after_url: Optional[str] = None,
        summary: Optional[Dict[str, Any]] = None,
    ) -> None:
        fields: List[str] = ["updated_at = ?"]
        values: List[Any] = [utc_now_iso()]
        mapping = {
            "status": status,
            "progress_pct": progress_pct,
            "current_stage": current_stage,
            "error_message": error_message,
            "location_provenance": location_provenance,
            "latitude": latitude,
            "longitude": longitude,
            "model_used": model_used,
            "annotated_url": annotated_url,
            "before_after_url": before_after_url,
            "summary_json": json.dumps(summary) if summary is not None else None,
        }
        for col, val in mapping.items():
            if val is not None:
                fields.append(f"{col} = ?")
                values.append(val)
        values.append(job_id)
        with get_connection(self.db_path) as conn:
            conn.execute(
                f"UPDATE analysis_jobs SET {', '.join(fields)} WHERE id = ?",
                values,
            )

    def _row_to_job(self, row: Any) -> AnalysisJobSummary:
        return AnalysisJobSummary(
            id=row["id"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            filename=row["filename"],
            media_type=row["media_type"],
            disaster_type=row["disaster_type"],
            source_type=row["source_type"],
            status=row["status"],
            progress_pct=row["progress_pct"],
            current_stage=row["current_stage"],
            error_message=row["error_message"],
            location_provenance=row["location_provenance"],
            latitude=row["latitude"],
            longitude=row["longitude"],
            aoi_radius_m=row["aoi_radius_m"],
            model_used=row["model_used"],
            confidence_threshold=row["confidence_threshold"],
            before_filename=row["before_filename"],
            original_url=row["original_url"],
            annotated_url=row["annotated_url"],
            before_after_url=row["before_after_url"],
            summary=json.loads(row["summary_json"] or "{}"),
        )

    def list_jobs(self, limit: int = 50) -> List[AnalysisJobSummary]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM analysis_jobs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [self._row_to_job(r) for r in rows]

    def get_job(self, job_id: str) -> Optional[AnalysisJobSummary]:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM analysis_jobs WHERE id = ?",
                (job_id,),
            ).fetchone()
        return self._row_to_job(row) if row else None

    def replace_detections(self, job_id: str, detections: List[DetectionRecord]) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute("DELETE FROM detections WHERE job_id = ?", (job_id,))
            conn.executemany(
                """
                INSERT INTO detections (
                    id, job_id, frame_index, timestamp_sec, track_id, class_name,
                    category, confidence, bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                    near_floodwater, verification_status, operator_notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        d.id,
                        job_id,
                        d.frame_index,
                        d.timestamp_sec,
                        d.track_id,
                        d.class_name,
                        d.category,
                        d.confidence,
                        d.bbox[0],
                        d.bbox[1],
                        d.bbox[2],
                        d.bbox[3],
                        1 if d.near_floodwater else 0,
                        d.verification_status,
                        d.operator_notes,
                    )
                    for d in detections
                ],
            )

    def list_detections(self, job_id: str) -> List[DetectionRecord]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM detections WHERE job_id = ? ORDER BY frame_index ASC, confidence DESC",
                (job_id,),
            ).fetchall()
        return [
            DetectionRecord(
                id=r["id"],
                job_id=r["job_id"],
                frame_index=r["frame_index"],
                timestamp_sec=r["timestamp_sec"],
                track_id=r["track_id"],
                class_name=r["class_name"],
                category=r["category"],
                confidence=r["confidence"],
                bbox=[r["bbox_x1"], r["bbox_y1"], r["bbox_x2"], r["bbox_y2"]],
                near_floodwater=bool(r["near_floodwater"]),
                verification_status=r["verification_status"],
                operator_notes=r["operator_notes"],
            )
            for r in rows
        ]

    def update_detection_verification(
        self, detection_id: str, status: VerificationStatus, notes: str
    ) -> bool:
        with get_connection(self.db_path) as conn:
            cur = conn.execute(
                "UPDATE detections SET verification_status = ?, operator_notes = ? WHERE id = ?",
                (status, notes, detection_id),
            )
            return cur.rowcount > 0

    def save_flood_metrics(self, metrics: FloodMetrics) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO flood_metrics (
                    job_id, flood_coverage_pct, estimated_affected_area_km2,
                    area_estimation_method, severity_score, severity_level,
                    water_polygon_count, road_overlap_pct, building_proximity_count,
                    before_after_delta_pct, frame_trend_json, flood_geojson_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    metrics.job_id,
                    metrics.flood_coverage_pct,
                    metrics.estimated_affected_area_km2,
                    metrics.area_estimation_method,
                    metrics.severity_score,
                    metrics.severity_level,
                    metrics.water_polygon_count,
                    metrics.road_overlap_pct,
                    metrics.building_proximity_count,
                    metrics.before_after_delta_pct,
                    json.dumps(metrics.frame_trend),
                    json.dumps(metrics.flood_geojson),
                ),
            )

    def get_flood_metrics(self, job_id: str) -> Optional[FloodMetrics]:
        with get_connection(self.db_path) as conn:
            row = conn.execute(
                "SELECT * FROM flood_metrics WHERE job_id = ?", (job_id,)
            ).fetchone()
        if not row:
            return None
        return FloodMetrics(
            job_id=row["job_id"],
            flood_coverage_pct=row["flood_coverage_pct"],
            estimated_affected_area_km2=row["estimated_affected_area_km2"],
            area_estimation_method=row["area_estimation_method"],
            severity_score=row["severity_score"],
            severity_level=row["severity_level"],
            water_polygon_count=row["water_polygon_count"],
            road_overlap_pct=row["road_overlap_pct"],
            building_proximity_count=row["building_proximity_count"],
            before_after_delta_pct=row["before_after_delta_pct"],
            frame_trend=json.loads(row["frame_trend_json"] or "[]"),
            flood_geojson=json.loads(row["flood_geojson_json"] or "{}"),
        )

    def replace_agent_runs(self, job_id: str, logs: List[AgentStepLog]) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute("DELETE FROM agent_runs WHERE job_id = ?", (job_id,))
            conn.executemany(
                """
                INSERT INTO agent_runs (
                    id, job_id, agent_name, step_order, status, duration_ms,
                    input_summary_json, output_summary_json, evidence_json,
                    uncertainty_notes, started_at, completed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        a.id,
                        job_id,
                        a.agent_name,
                        a.step_order,
                        a.status,
                        a.duration_ms,
                        json.dumps(a.input_summary),
                        json.dumps(a.output_summary),
                        json.dumps(a.evidence),
                        a.uncertainty_notes,
                        a.started_at,
                        a.completed_at,
                    )
                    for a in logs
                ],
            )

    def list_agent_runs(self, job_id: str) -> List[AgentStepLog]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM agent_runs WHERE job_id = ? ORDER BY step_order ASC",
                (job_id,),
            ).fetchall()
        return [
            AgentStepLog(
                id=r["id"],
                job_id=r["job_id"],
                agent_name=r["agent_name"],
                step_order=r["step_order"],
                status=r["status"],
                duration_ms=r["duration_ms"],
                input_summary=json.loads(r["input_summary_json"] or "{}"),
                output_summary=json.loads(r["output_summary_json"] or "{}"),
                evidence=json.loads(r["evidence_json"] or "[]"),
                uncertainty_notes=r["uncertainty_notes"],
                started_at=r["started_at"],
                completed_at=r["completed_at"],
            )
            for r in rows
        ]

    def replace_rescue_zones(self, job_id: str, zones: List[RescueZonePriority]) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute("DELETE FROM rescue_zones WHERE job_id = ?", (job_id,))
            conn.executemany(
                """
                INSERT INTO rescue_zones (
                    id, job_id, zone_label, priority_score, priority_level,
                    people_detected_estimate, potentially_affected_buildings,
                    vehicles_detected, blocked_roads_count, flood_coverage_pct,
                    latitude, longitude, location_provenance, evidence_json,
                    uncertainty_note, verification_status, operator_notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        z.id,
                        job_id,
                        z.zone_label,
                        z.priority_score,
                        z.priority_level,
                        z.people_detected_estimate,
                        z.potentially_affected_buildings,
                        z.vehicles_detected,
                        z.blocked_roads_count,
                        z.flood_coverage_pct,
                        z.latitude,
                        z.longitude,
                        z.location_provenance,
                        json.dumps(z.evidence),
                        z.uncertainty_note,
                        z.verification_status,
                        z.operator_notes,
                    )
                    for z in zones
                ],
            )

    def list_rescue_zones(self, job_id: str) -> List[RescueZonePriority]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM rescue_zones WHERE job_id = ? ORDER BY priority_score DESC",
                (job_id,),
            ).fetchall()
        return [
            RescueZonePriority(
                id=r["id"],
                job_id=r["job_id"],
                zone_label=r["zone_label"],
                priority_score=r["priority_score"],
                priority_level=r["priority_level"],
                people_detected_estimate=r["people_detected_estimate"],
                potentially_affected_buildings=r["potentially_affected_buildings"],
                vehicles_detected=r["vehicles_detected"],
                blocked_roads_count=r["blocked_roads_count"],
                flood_coverage_pct=r["flood_coverage_pct"],
                latitude=r["latitude"],
                longitude=r["longitude"],
                location_provenance=r["location_provenance"],
                evidence=json.loads(r["evidence_json"] or "[]"),
                uncertainty_note=r["uncertainty_note"],
                verification_status=r["verification_status"],
                operator_notes=r["operator_notes"],
            )
            for r in rows
        ]

    def update_zone_verification(
        self, zone_id: str, status: VerificationStatus, notes: str
    ) -> bool:
        with get_connection(self.db_path) as conn:
            cur = conn.execute(
                "UPDATE rescue_zones SET verification_status = ?, operator_notes = ? WHERE id = ?",
                (status, notes, zone_id),
            )
            return cur.rowcount > 0

    def replace_resources(self, job_id: str, items: List[ResourceRecommendation]) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute("DELETE FROM resource_recommendations WHERE job_id = ?", (job_id,))
            conn.executemany(
                """
                INSERT INTO resource_recommendations (
                    id, job_id, resource_type, recommended_qty, available_baseline,
                    gap_qty, unit, rationale, evidence_json, uncertainty_note,
                    approval_status, operator_notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        r.id,
                        job_id,
                        r.resource_type,
                        r.recommended_qty,
                        r.available_baseline,
                        r.gap_qty,
                        r.unit,
                        r.rationale,
                        json.dumps(r.evidence),
                        r.uncertainty_note,
                        r.approval_status,
                        r.operator_notes,
                    )
                    for r in items
                ],
            )

    def list_resources(self, job_id: str) -> List[ResourceRecommendation]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM resource_recommendations WHERE job_id = ?", (job_id,)
            ).fetchall()
        return [
            ResourceRecommendation(
                id=r["id"],
                job_id=r["job_id"],
                resource_type=r["resource_type"],
                recommended_qty=r["recommended_qty"],
                available_baseline=r["available_baseline"],
                gap_qty=r["gap_qty"],
                unit=r["unit"],
                rationale=r["rationale"],
                evidence=json.loads(r["evidence_json"] or "[]"),
                uncertainty_note=r["uncertainty_note"],
                approval_status=r["approval_status"],
                operator_notes=r["operator_notes"],
            )
            for r in rows
        ]

    def update_resource_approval(
        self, resource_id: str, status: VerificationStatus, notes: str
    ) -> bool:
        with get_connection(self.db_path) as conn:
            cur = conn.execute(
                "UPDATE resource_recommendations SET approval_status = ?, operator_notes = ? WHERE id = ?",
                (status, notes, resource_id),
            )
            return cur.rowcount > 0

    def replace_routes(self, job_id: str, routes: List[RouteRecommendation]) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute("DELETE FROM route_recommendations WHERE job_id = ?", (job_id,))
            conn.executemany(
                """
                INSERT INTO route_recommendations (
                    id, job_id, route_name, origin_label, destination_label,
                    distance_km, status, safety_score, path_geojson_json,
                    evidence_json, uncertainty_note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        rt.id,
                        job_id,
                        rt.route_name,
                        rt.origin_label,
                        rt.destination_label,
                        rt.distance_km,
                        rt.status,
                        rt.safety_score,
                        json.dumps(rt.path_geojson),
                        json.dumps(rt.evidence),
                        rt.uncertainty_note,
                    )
                    for rt in routes
                ],
            )

    def list_routes(self, job_id: str) -> List[RouteRecommendation]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM route_recommendations WHERE job_id = ? ORDER BY safety_score DESC",
                (job_id,),
            ).fetchall()
        return [
            RouteRecommendation(
                id=r["id"],
                job_id=r["job_id"],
                route_name=r["route_name"],
                origin_label=r["origin_label"],
                destination_label=r["destination_label"],
                distance_km=r["distance_km"],
                status=r["status"],
                safety_score=r["safety_score"],
                path_geojson=json.loads(r["path_geojson_json"] or "{}"),
                evidence=json.loads(r["evidence_json"] or "[]"),
                uncertainty_note=r["uncertainty_note"],
            )
            for r in rows
        ]

    def replace_survivor_tracks(self, job_id: str, tracks: List[SurvivorTrackRecord]) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute("DELETE FROM survivor_tracks WHERE job_id = ?", (job_id,))
            conn.executemany(
                """
                INSERT INTO survivor_tracks (
                    id, job_id, track_label, track_id, category, class_name,
                    first_seen_frame, last_seen_frame, first_seen_sec, last_seen_sec,
                    observation_count, max_confidence, last_bbox_json, near_floodwater,
                    latitude, longitude, location_provenance, verification_status, evidence_note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        t.id,
                        job_id,
                        t.track_label,
                        t.track_id,
                        t.category,
                        t.class_name,
                        t.first_seen_frame,
                        t.last_seen_frame,
                        t.first_seen_sec,
                        t.last_seen_sec,
                        t.observation_count,
                        t.max_confidence,
                        json.dumps(t.last_bbox),
                        1 if t.near_floodwater else 0,
                        t.latitude,
                        t.longitude,
                        t.location_provenance,
                        t.verification_status,
                        t.evidence_note,
                    )
                    for t in tracks
                ],
            )

    def list_survivor_tracks(self, job_id: str) -> List[SurvivorTrackRecord]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM survivor_tracks WHERE job_id = ? ORDER BY last_seen_sec DESC",
                (job_id,),
            ).fetchall()
        return [
            SurvivorTrackRecord(
                id=r["id"],
                job_id=r["job_id"],
                track_label=r["track_label"],
                track_id=r["track_id"],
                category=r["category"],
                class_name=r["class_name"],
                first_seen_frame=r["first_seen_frame"],
                last_seen_frame=r["last_seen_frame"],
                first_seen_sec=r["first_seen_sec"],
                last_seen_sec=r["last_seen_sec"],
                observation_count=r["observation_count"],
                max_confidence=r["max_confidence"],
                last_bbox=json.loads(r["last_bbox_json"] or "[]"),
                near_floodwater=bool(r["near_floodwater"]),
                latitude=r["latitude"],
                longitude=r["longitude"],
                location_provenance=r["location_provenance"],
                verification_status=r["verification_status"],
                evidence_note=r["evidence_note"],
            )
            for r in rows
        ]

    def replace_infrastructure_impacts(self, job_id: str, items: List[InfrastructureImpactItem]) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute("DELETE FROM infrastructure_impacts WHERE job_id = ?", (job_id,))
            conn.executemany(
                """
                INSERT INTO infrastructure_impacts (
                    id, job_id, name, kind, latitude, longitude, impact_status,
                    distance_to_flood_m, source_type, evidence_note, verification_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        it.id,
                        job_id,
                        it.name,
                        it.kind,
                        it.latitude,
                        it.longitude,
                        it.impact_status,
                        it.distance_to_flood_m,
                        it.source_type,
                        it.evidence_note,
                        it.verification_status,
                    )
                    for it in items
                ],
            )

    def list_infrastructure_impacts(self, job_id: str) -> List[InfrastructureImpactItem]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM infrastructure_impacts WHERE job_id = ?",
                (job_id,),
            ).fetchall()
        return [
            InfrastructureImpactItem(
                id=r["id"],
                job_id=r["job_id"],
                name=r["name"],
                kind=r["kind"],
                latitude=r["latitude"],
                longitude=r["longitude"],
                impact_status=r["impact_status"],
                distance_to_flood_m=r["distance_to_flood_m"],
                source_type=r["source_type"],
                evidence_note=r["evidence_note"],
                verification_status=r["verification_status"],
            )
            for r in rows
        ]

    def upsert_road_override(self, job_id: str, road_id: str, road_name: str, status: str, notes: str = "") -> None:
        with get_connection(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO road_overrides (job_id, road_id, road_name, status, notes, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (job_id, road_id, road_name, status, notes, utc_now_iso()),
            )

    def list_road_overrides(self, job_id: str) -> Dict[str, Dict[str, str]]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM road_overrides WHERE job_id = ?", (job_id,)
            ).fetchall()
        return {
            r["road_id"]: {
                "road_id": r["road_id"],
                "road_name": r["road_name"],
                "status": r["status"],
                "notes": r["notes"],
                "updated_at": r["updated_at"],
            }
            for r in rows
        }

    def replace_cross_source_checks(self, job_id: str, findings: List[CrossSourceFinding]) -> None:
        with get_connection(self.db_path) as conn:
            conn.execute("DELETE FROM cross_source_checks WHERE job_id = ?", (job_id,))
            conn.executemany(
                """
                INSERT INTO cross_source_checks (
                    id, job_id, check_name, sources_compared_json, status, severity,
                    summary, recommended_action, evidence_json, verification_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        f.id,
                        job_id,
                        f.check_name,
                        json.dumps(f.sources_compared),
                        f.status,
                        f.severity,
                        f.summary,
                        f.recommended_action,
                        json.dumps(f.evidence),
                        f.verification_status,
                    )
                    for f in findings
                ],
            )

    def list_cross_source_checks(self, job_id: str) -> List[CrossSourceFinding]:
        with get_connection(self.db_path) as conn:
            rows = conn.execute(
                "SELECT * FROM cross_source_checks WHERE job_id = ?", (job_id,)
            ).fetchall()
        return [
            CrossSourceFinding(
                id=r["id"],
                job_id=r["job_id"],
                check_name=r["check_name"],
                sources_compared=json.loads(r["sources_compared_json"] or "[]"),
                status=r["status"],
                severity=r["severity"],
                summary=r["summary"],
                recommended_action=r["recommended_action"],
                evidence=json.loads(r["evidence_json"] or "[]"),
                verification_status=r["verification_status"],
            )
            for r in rows
        ]

    def update_cross_source_verification(self, check_id: str, status: VerificationStatus) -> bool:
        with get_connection(self.db_path) as conn:
            cur = conn.execute(
                "UPDATE cross_source_checks SET verification_status = ? WHERE id = ?",
                (status, check_id),
            )
            return cur.rowcount > 0

