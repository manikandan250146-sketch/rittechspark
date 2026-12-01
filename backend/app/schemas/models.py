from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


LocationProvenance = Literal[
    "exif_gps",
    "metadata_coords",
    "user_aoi",
    "sample_dataset",
    "unlocated_pixel_space",
]

DataSourceType = Literal[
    "uploaded_media",
    "live_api",
    "sample_dataset",
    "simulated_fallback",
    "not_configured",
]

VerificationStatus = Literal[
    "candidate_detection",
    "pending_review",
    "verified_by_operator",
    "flagged_false_positive",
    "approved_for_briefing",
]

DisasterType = Literal["flood", "earthquake", "landslide", "wildfire"]


class DisasterModuleInfo(BaseModel):
    id: DisasterType
    name: str
    implemented: bool
    status: Literal["active_mvp", "planned_module"]
    summary: str
    supported_capabilities: List[str]
    limitations: List[str]


class DetectionRecord(BaseModel):
    id: str
    job_id: str
    frame_index: int
    timestamp_sec: float
    track_id: Optional[int] = None
    class_name: str
    category: Literal[
        "person",
        "vehicle",
        "building",
        "road",
        "bridge",
        "debris",
        "other",
    ]
    confidence: float
    bbox: List[float]  # [x1, y1, x2, y2] in pixel space
    near_floodwater: bool = False
    verification_status: VerificationStatus = "candidate_detection"
    operator_notes: str = ""


class FloodMetrics(BaseModel):
    job_id: str
    flood_coverage_pct: float
    estimated_affected_area_km2: Optional[float] = None
    area_estimation_method: str
    severity_score: float
    severity_level: Literal["LOW", "MODERATE", "HIGH", "CRITICAL"]
    water_polygon_count: int
    road_overlap_pct: float
    building_proximity_count: int
    before_after_delta_pct: Optional[float] = None
    frame_trend: List[Dict[str, Any]] = Field(default_factory=list)
    flood_geojson: Dict[str, Any] = Field(default_factory=dict)


class AgentStepLog(BaseModel):
    id: str
    job_id: str
    agent_name: str
    step_order: int
    status: Literal["pending", "running", "completed", "failed", "skipped"]
    duration_ms: float
    input_summary: Dict[str, Any] = Field(default_factory=dict)
    output_summary: Dict[str, Any] = Field(default_factory=dict)
    evidence: List[str] = Field(default_factory=list)
    uncertainty_notes: str = ""
    started_at: str
    completed_at: str


class RescueZonePriority(BaseModel):
    id: str
    job_id: str
    zone_label: str
    priority_score: float
    priority_level: Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
    people_detected_estimate: int
    potentially_affected_buildings: int
    vehicles_detected: int
    blocked_roads_count: int
    flood_coverage_pct: float
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    location_provenance: LocationProvenance
    evidence: List[str] = Field(default_factory=list)
    uncertainty_note: str
    verification_status: VerificationStatus = "pending_review"
    operator_notes: str = ""


class ResourceRecommendation(BaseModel):
    id: str
    job_id: str
    resource_type: str
    recommended_qty: int
    available_baseline: int
    gap_qty: int
    unit: str
    rationale: str
    evidence: List[str] = Field(default_factory=list)
    uncertainty_note: str
    approval_status: VerificationStatus = "pending_review"
    operator_notes: str = ""


class RouteRecommendation(BaseModel):
    id: str
    job_id: str
    route_name: str
    origin_label: str
    destination_label: str
    distance_km: float
    status: Literal["accessible", "caution_partial_flood", "blocked", "unlocated_conceptual"]
    safety_score: float
    path_geojson: Dict[str, Any] = Field(default_factory=dict)
    evidence: List[str] = Field(default_factory=list)
    uncertainty_note: str


class AnalysisJobSummary(BaseModel):
    id: str
    created_at: str
    updated_at: str
    filename: str
    media_type: Literal["image", "video"]
    disaster_type: DisasterType
    source_type: DataSourceType
    status: Literal["queued", "processing", "completed", "failed"]
    progress_pct: int
    current_stage: str
    error_message: Optional[str] = None
    location_provenance: LocationProvenance
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    aoi_radius_m: float = 1200.0
    model_used: str = ""
    confidence_threshold: float = 0.25
    before_filename: Optional[str] = None
    original_url: Optional[str] = None
    annotated_url: Optional[str] = None
    before_after_url: Optional[str] = None
    summary: Dict[str, Any] = Field(default_factory=dict)


class HumanVerificationUpdate(BaseModel):
    verification_status: VerificationStatus
    operator_notes: str = ""


class SettingsUpdateRequest(BaseModel):
    yolo_confidence_threshold: Optional[float] = Field(default=None, ge=0.05, le=0.95)
    yolo_iou_threshold: Optional[float] = Field(default=None, ge=0.1, le=0.95)
    video_sample_fps: Optional[float] = Field(default=None, ge=0.2, le=10.0)
    max_video_frames: Optional[int] = Field(default=None, ge=1, le=300)


class SurvivorTrackRecord(BaseModel):
    id: str
    job_id: str
    track_label: str
    track_id: Optional[int] = None
    category: Literal["person", "vehicle"]
    class_name: str
    first_seen_frame: int
    last_seen_frame: int
    first_seen_sec: float
    last_seen_sec: float
    observation_count: int
    max_confidence: float
    last_bbox: List[float]
    near_floodwater: bool
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    location_provenance: LocationProvenance
    verification_status: VerificationStatus = "candidate_detection"
    evidence_note: str = ""


class InfrastructureImpactItem(BaseModel):
    id: str
    job_id: str
    name: str
    kind: Literal["hospital", "school", "shelter", "bridge", "power_substation"]
    latitude: float
    longitude: float
    impact_status: Literal["intersecting_flood", "near_flood_zone", "clear", "unlocated"]
    distance_to_flood_m: Optional[float] = None
    source_type: DataSourceType
    evidence_note: str
    verification_status: VerificationStatus = "pending_review"


class CrossSourceFinding(BaseModel):
    id: str
    job_id: str
    check_name: str
    sources_compared: List[str]
    status: Literal["consistent", "conflict_detected", "outdated_or_fallback", "incomplete_data"]
    severity: Literal["info", "warning", "critical"]
    summary: str
    recommended_action: str
    evidence: List[str] = Field(default_factory=list)
    verification_status: VerificationStatus = "pending_review"


class RoadOverrideRequest(BaseModel):
    road_id: str
    road_name: str = ""
    status: Literal["verified_blocked", "verified_clear"]
    notes: str = ""

