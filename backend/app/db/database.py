from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from app.config import settings


SCHEMA_SQL = """
PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS analysis_jobs (
    id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    filename TEXT NOT NULL,
    media_type TEXT NOT NULL,
    disaster_type TEXT NOT NULL,
    source_type TEXT NOT NULL,
    status TEXT NOT NULL,
    progress_pct INTEGER NOT NULL DEFAULT 0,
    current_stage TEXT NOT NULL DEFAULT 'queued',
    error_message TEXT,
    location_provenance TEXT NOT NULL,
    latitude REAL,
    longitude REAL,
    aoi_radius_m REAL NOT NULL DEFAULT 1200.0,
    model_used TEXT NOT NULL DEFAULT '',
    confidence_threshold REAL NOT NULL DEFAULT 0.25,
    before_filename TEXT,
    original_url TEXT,
    annotated_url TEXT,
    before_after_url TEXT,
    summary_json TEXT NOT NULL DEFAULT '{}'
);

CREATE TABLE IF NOT EXISTS detections (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    frame_index INTEGER NOT NULL DEFAULT 0,
    timestamp_sec REAL NOT NULL DEFAULT 0.0,
    track_id INTEGER,
    class_name TEXT NOT NULL,
    category TEXT NOT NULL,
    confidence REAL NOT NULL,
    bbox_x1 REAL NOT NULL,
    bbox_y1 REAL NOT NULL,
    bbox_x2 REAL NOT NULL,
    bbox_y2 REAL NOT NULL,
    near_floodwater INTEGER NOT NULL DEFAULT 0,
    verification_status TEXT NOT NULL DEFAULT 'candidate_detection',
    operator_notes TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (job_id) REFERENCES analysis_jobs(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_detections_job ON detections(job_id);

CREATE TABLE IF NOT EXISTS flood_metrics (
    job_id TEXT PRIMARY KEY,
    flood_coverage_pct REAL NOT NULL,
    estimated_affected_area_km2 REAL,
    area_estimation_method TEXT NOT NULL,
    severity_score REAL NOT NULL,
    severity_level TEXT NOT NULL,
    water_polygon_count INTEGER NOT NULL DEFAULT 0,
    road_overlap_pct REAL NOT NULL DEFAULT 0.0,
    building_proximity_count INTEGER NOT NULL DEFAULT 0,
    before_after_delta_pct REAL,
    frame_trend_json TEXT NOT NULL DEFAULT '[]',
    flood_geojson_json TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY (job_id) REFERENCES analysis_jobs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS agent_runs (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    agent_name TEXT NOT NULL,
    step_order INTEGER NOT NULL,
    status TEXT NOT NULL,
    duration_ms REAL NOT NULL DEFAULT 0.0,
    input_summary_json TEXT NOT NULL DEFAULT '{}',
    output_summary_json TEXT NOT NULL DEFAULT '{}',
    evidence_json TEXT NOT NULL DEFAULT '[]',
    uncertainty_notes TEXT NOT NULL DEFAULT '',
    started_at TEXT NOT NULL,
    completed_at TEXT NOT NULL,
    FOREIGN KEY (job_id) REFERENCES analysis_jobs(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_agent_runs_job ON agent_runs(job_id, step_order);

CREATE TABLE IF NOT EXISTS rescue_zones (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    zone_label TEXT NOT NULL,
    priority_score REAL NOT NULL,
    priority_level TEXT NOT NULL,
    people_detected_estimate INTEGER NOT NULL DEFAULT 0,
    potentially_affected_buildings INTEGER NOT NULL DEFAULT 0,
    vehicles_detected INTEGER NOT NULL DEFAULT 0,
    blocked_roads_count INTEGER NOT NULL DEFAULT 0,
    flood_coverage_pct REAL NOT NULL DEFAULT 0.0,
    latitude REAL,
    longitude REAL,
    location_provenance TEXT NOT NULL,
    evidence_json TEXT NOT NULL DEFAULT '[]',
    uncertainty_note TEXT NOT NULL DEFAULT '',
    verification_status TEXT NOT NULL DEFAULT 'pending_review',
    operator_notes TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (job_id) REFERENCES analysis_jobs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS resource_recommendations (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    resource_type TEXT NOT NULL,
    recommended_qty INTEGER NOT NULL,
    available_baseline INTEGER NOT NULL,
    gap_qty INTEGER NOT NULL,
    unit TEXT NOT NULL,
    rationale TEXT NOT NULL,
    evidence_json TEXT NOT NULL DEFAULT '[]',
    uncertainty_note TEXT NOT NULL DEFAULT '',
    approval_status TEXT NOT NULL DEFAULT 'pending_review',
    operator_notes TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (job_id) REFERENCES analysis_jobs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS route_recommendations (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    route_name TEXT NOT NULL,
    origin_label TEXT NOT NULL,
    destination_label TEXT NOT NULL,
    distance_km REAL NOT NULL,
    status TEXT NOT NULL,
    safety_score REAL NOT NULL,
    path_geojson_json TEXT NOT NULL DEFAULT '{}',
    evidence_json TEXT NOT NULL DEFAULT '[]',
    uncertainty_note TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (job_id) REFERENCES analysis_jobs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS survivor_tracks (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    track_label TEXT NOT NULL,
    track_id INTEGER,
    category TEXT NOT NULL,
    class_name TEXT NOT NULL,
    first_seen_frame INTEGER NOT NULL,
    last_seen_frame INTEGER NOT NULL,
    first_seen_sec REAL NOT NULL,
    last_seen_sec REAL NOT NULL,
    observation_count INTEGER NOT NULL,
    max_confidence REAL NOT NULL,
    last_bbox_json TEXT NOT NULL,
    near_floodwater INTEGER NOT NULL DEFAULT 0,
    latitude REAL,
    longitude REAL,
    location_provenance TEXT NOT NULL,
    verification_status TEXT NOT NULL DEFAULT 'candidate_detection',
    evidence_note TEXT NOT NULL DEFAULT '',
    FOREIGN KEY (job_id) REFERENCES analysis_jobs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS infrastructure_impacts (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    name TEXT NOT NULL,
    kind TEXT NOT NULL,
    latitude REAL NOT NULL,
    longitude REAL NOT NULL,
    impact_status TEXT NOT NULL,
    distance_to_flood_m REAL,
    source_type TEXT NOT NULL,
    evidence_note TEXT NOT NULL,
    verification_status TEXT NOT NULL DEFAULT 'pending_review',
    FOREIGN KEY (job_id) REFERENCES analysis_jobs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS road_overrides (
    job_id TEXT NOT NULL,
    road_id TEXT NOT NULL,
    road_name TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL,
    PRIMARY KEY (job_id, road_id),
    FOREIGN KEY (job_id) REFERENCES analysis_jobs(id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS cross_source_checks (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL,
    check_name TEXT NOT NULL,
    sources_compared_json TEXT NOT NULL,
    status TEXT NOT NULL,
    severity TEXT NOT NULL,
    summary TEXT NOT NULL,
    recommended_action TEXT NOT NULL,
    evidence_json TEXT NOT NULL DEFAULT '[]',
    verification_status TEXT NOT NULL DEFAULT 'pending_review',
    FOREIGN KEY (job_id) REFERENCES analysis_jobs(id) ON DELETE CASCADE
);
"""


def init_db(db_path: Path | None = None) -> Path:
    target = db_path or settings.db_file
    target.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(str(target), timeout=30.0) as conn:
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    return target


@contextmanager
def get_connection(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    target = db_path or settings.db_file
    conn = sqlite3.connect(str(target), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()
