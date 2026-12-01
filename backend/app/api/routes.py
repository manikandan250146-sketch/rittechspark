from __future__ import annotations

import json
import shutil
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response

from app.agents.orchestrator import DisasterOrchestrator
from app.config import logger, settings
from app.db.repository import FloodGuardRepository, utc_now_iso
from app.disasters.registry import get_disaster_module, list_disaster_modules
from app.integrations.external_connectors import get_external_connectors_status
from app.integrations.geocoding_routing import nominatim_reverse, nominatim_search, osrm_driving_route
from app.reports.exporters import build_detections_csv, build_geojson_bundle
from app.reports.pdf_generator import build_assessment_pdf
from app.sample_builder import ensure_sample_dataset, list_sample_manifests
from app.schemas.models import (
    AnalysisJobSummary,
    DisasterType,
    HumanVerificationUpdate,
    RoadOverrideRequest,
    SettingsUpdateRequest,
)
from app.vision.before_after import compare_before_after


router = APIRouter(prefix="/api", tags=["floodguard"])
repo = FloodGuardRepository()
orchestrator = DisasterOrchestrator(repo)

ALLOWED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".mp4", ".mov"}


def _run_job_in_thread(
    *,
    job_id: str,
    file_path: Path,
    before_path: Optional[Path],
    user_lat: Optional[float],
    user_lon: Optional[float],
    aoi_radius_m: float,
    is_sample: bool,
    conf_threshold: Optional[float],
) -> None:
    try:
        orchestrator.run_pipeline(
            job_id=job_id,
            file_path=file_path,
            before_path=before_path,
            user_lat=user_lat,
            user_lon=user_lon,
            aoi_radius_m=aoi_radius_m,
            is_sample=is_sample,
            conf_threshold=conf_threshold,
        )
    except Exception as exc:
        logger.error("Background analysis failed for %s: %s", job_id, exc)


@router.get("/health")
def health_check() -> Dict[str, Any]:
    import torch

    return {
        "status": "ok",
        "service": "FLOODGUARD AI",
        "cuda_available": torch.cuda.is_available(),
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "active_disaster_mvp": "flood",
    }


@router.get("/disasters")
def get_disasters():
    return {"modules": [m.model_dump() for m in list_disaster_modules()]}


@router.get("/integrations/status")
def integrations_status():
    return {"connectors": get_external_connectors_status()}


@router.get("/settings")
def get_settings():
    return settings.safe_public_dict()


@router.patch("/settings")
def update_settings(payload: SettingsUpdateRequest):
    if payload.yolo_confidence_threshold is not None:
        settings.yolo_confidence_threshold = payload.yolo_confidence_threshold
    if payload.yolo_iou_threshold is not None:
        settings.yolo_iou_threshold = payload.yolo_iou_threshold
    if payload.video_sample_fps is not None:
        settings.video_sample_fps = payload.video_sample_fps
    if payload.max_video_frames is not None:
        settings.max_video_frames = payload.max_video_frames
    return settings.safe_public_dict()


@router.get("/samples")
def get_samples():
    ensure_sample_dataset()
    return {"samples": list_sample_manifests()}


@router.post("/analyze/upload")
async def analyze_upload(
    file: UploadFile = File(...),
    before_file: Optional[UploadFile] = File(default=None),
    disaster_type: DisasterType = Form(default="flood"),
    latitude: Optional[float] = Form(default=None),
    longitude: Optional[float] = Form(default=None),
    aoi_radius_m: float = Form(default=1200.0),
    confidence_threshold: Optional[float] = Form(default=None),
):
    mod = get_disaster_module(disaster_type)
    if not mod.implemented:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Module '{disaster_type}' is a planned architectural placeholder and is not yet active. "
                "Please select 'flood' for live MVP inference."
            ),
        )

    orig_name = file.filename or "upload.jpg"
    suffix = Path(orig_name).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file extension '{suffix}'. Allowed: JPG, PNG, MP4, MOV.",
        )

    if latitude is not None and not (-90.0 <= latitude <= 90.0):
        raise HTTPException(status_code=400, detail="Latitude must be between -90 and 90.")
    if longitude is not None and not (-180.0 <= longitude <= 180.0):
        raise HTTPException(status_code=400, detail="Longitude must be between -180 and 180.")
    if (latitude is None) != (longitude is None):
        raise HTTPException(status_code=400, detail="Provide both latitude and longitude, or leave both empty.")

    job_id = f"fg-{uuid.uuid4().hex[:10]}"
    saved_name = f"{job_id}_input{suffix}"
    saved_path = settings.uploads_path / saved_name
    with saved_path.open("wb") as out:
        shutil.copyfileobj(file.file, out)

    before_path: Optional[Path] = None
    before_name: Optional[str] = None
    if before_file and before_file.filename:
        bsuf = Path(before_file.filename).suffix.lower()
        if bsuf not in {".jpg", ".jpeg", ".png"}:
            raise HTTPException(status_code=400, detail="Before-image must be JPG or PNG.")
        before_name = before_file.filename
        before_path = settings.uploads_path / f"{job_id}_before{bsuf}"
        with before_path.open("wb") as bout:
            shutil.copyfileobj(before_file.file, bout)

    media_type = "video" if suffix in {".mp4", ".mov"} else "image"
    conf = confidence_threshold if confidence_threshold is not None else settings.yolo_confidence_threshold
    now = utc_now_iso()

    job = AnalysisJobSummary(
        id=job_id,
        created_at=now,
        updated_at=now,
        filename=orig_name,
        media_type=media_type,  # type: ignore[arg-type]
        disaster_type=disaster_type,
        source_type="uploaded_media",
        status="queued",
        progress_pct=5,
        current_stage="File validated; queued for 8-agent pipeline",
        location_provenance="user_aoi" if latitude is not None else "unlocated_pixel_space",
        latitude=latitude,
        longitude=longitude,
        aoi_radius_m=aoi_radius_m,
        confidence_threshold=conf,
        before_filename=before_name,
        original_url=f"/uploads/{saved_name}",
    )
    repo.create_job(job)

    t = threading.Thread(
        target=_run_job_in_thread,
        kwargs={
            "job_id": job_id,
            "file_path": saved_path,
            "before_path": before_path,
            "user_lat": latitude,
            "user_lon": longitude,
            "aoi_radius_m": aoi_radius_m,
            "is_sample": False,
            "conf_threshold": conf,
        },
        daemon=True,
    )
    t.start()
    return {"job": job.model_dump()}


@router.post("/analyze/sample/{sample_id}")
def analyze_sample(sample_id: str, confidence_threshold: Optional[float] = None):
    ensure_sample_dataset()
    samples = {s["id"]: s for s in list_sample_manifests()}
    if sample_id not in samples:
        raise HTTPException(status_code=404, detail=f"Sample '{sample_id}' not found.")
    sample = samples[sample_id]

    src_path = settings.samples_path / sample["filename"]
    if not src_path.exists():
        raise HTTPException(status_code=404, detail="Sample media file missing on disk.")

    job_id = f"fg-{uuid.uuid4().hex[:10]}"
    suffix = src_path.suffix.lower()
    saved_name = f"{job_id}_input{suffix}"
    saved_path = settings.uploads_path / saved_name
    shutil.copy2(src_path, saved_path)

    before_path: Optional[Path] = None
    before_name: Optional[str] = sample.get("before_filename")
    if before_name:
        b_src = settings.samples_path / before_name
        if b_src.exists():
            before_path = settings.uploads_path / f"{job_id}_before{b_src.suffix.lower()}"
            shutil.copy2(b_src, before_path)

    conf = confidence_threshold if confidence_threshold is not None else settings.yolo_confidence_threshold
    now = utc_now_iso()
    job = AnalysisJobSummary(
        id=job_id,
        created_at=now,
        updated_at=now,
        filename=sample["filename"],
        media_type=sample["media_type"],
        disaster_type="flood",
        source_type="sample_dataset",
        status="queued",
        progress_pct=5,
        current_stage=f"Loaded offline sample '{sample['title']}'",
        location_provenance="sample_dataset",
        latitude=sample.get("latitude"),
        longitude=sample.get("longitude"),
        aoi_radius_m=float(sample.get("aoi_radius_m", 1200.0)),
        confidence_threshold=conf,
        before_filename=before_name,
        original_url=f"/uploads/{saved_name}",
    )
    repo.create_job(job)

    t = threading.Thread(
        target=_run_job_in_thread,
        kwargs={
            "job_id": job_id,
            "file_path": saved_path,
            "before_path": before_path,
            "user_lat": sample.get("latitude"),
            "user_lon": sample.get("longitude"),
            "aoi_radius_m": float(sample.get("aoi_radius_m", 1200.0)),
            "is_sample": True,
            "conf_threshold": conf,
        },
        daemon=True,
    )
    t.start()
    return {"job": job.model_dump()}


@router.get("/jobs")
def list_jobs(limit: int = 40):
    jobs = repo.list_jobs(limit=limit)
    return {"jobs": [j.model_dump() for j in jobs]}


@router.get("/jobs/{job_id}")
def get_job_detail(job_id: str):
    job = repo.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")
    metrics = repo.get_flood_metrics(job_id)
    detections = repo.list_detections(job_id)
    agent_runs = repo.list_agent_runs(job_id)
    rescue_zones = repo.list_rescue_zones(job_id)
    resources = repo.list_resources(job_id)
    routes = repo.list_routes(job_id)
    survivor_tracks = repo.list_survivor_tracks(job_id)
    infrastructure_impacts = repo.list_infrastructure_impacts(job_id)
    cross_source_checks = repo.list_cross_source_checks(job_id)
    road_overrides = repo.list_road_overrides(job_id)
    return {
        "job": job.model_dump(),
        "flood_metrics": metrics.model_dump() if metrics else None,
        "detections": [d.model_dump() for d in detections],
        "agent_runs": [a.model_dump() for a in agent_runs],
        "rescue_zones": [z.model_dump() for z in rescue_zones],
        "resources": [r.model_dump() for r in resources],
        "routes": [rt.model_dump() for rt in routes],
        "survivor_tracks": [t.model_dump() for t in survivor_tracks],
        "infrastructure_impacts": [i.model_dump() for i in infrastructure_impacts],
        "cross_source_checks": [c.model_dump() for c in cross_source_checks],
        "road_overrides": road_overrides,
    }


@router.get("/jobs/{job_id}/survivor-tracks")
def get_survivor_tracks(job_id: str):
    return {"tracks": [t.model_dump() for t in repo.list_survivor_tracks(job_id)]}


@router.get("/jobs/{job_id}/infrastructure-impact")
def get_infrastructure_impact(job_id: str):
    return {"items": [i.model_dump() for i in repo.list_infrastructure_impacts(job_id)]}


@router.get("/jobs/{job_id}/cross-source")
def get_cross_source(job_id: str):
    return {"checks": [c.model_dump() for c in repo.list_cross_source_checks(job_id)]}


@router.patch("/cross-source/{check_id}/verify")
def verify_cross_source(check_id: str, payload: HumanVerificationUpdate):
    ok = repo.update_cross_source_verification(check_id, payload.verification_status)
    if not ok:
        raise HTTPException(status_code=404, detail="Cross-source check not found.")
    return {"updated": True, "id": check_id, "verification_status": payload.verification_status}


@router.post("/jobs/{job_id}/replan-routes")
def replan_job_routes(job_id: str, payload: Optional[RoadOverrideRequest] = None):
    if payload is not None:
        repo.upsert_road_override(
            job_id, payload.road_id, payload.road_name, payload.status, payload.notes
        )
    try:
        res = orchestrator.replan_routes(job_id)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return res


@router.post("/analyze/change")
async def analyze_flood_change(
    before_file: UploadFile = File(...),
    after_file: UploadFile = File(...),
    before_timestamp: str = Form(default="T0 (Pre-Flood)"),
    after_timestamp: str = Form(default="T1 (Post-Flood)"),
):
    import cv2

    b_suf = Path(before_file.filename or "before.jpg").suffix.lower()
    a_suf = Path(after_file.filename or "after.jpg").suffix.lower()
    if b_suf not in {".jpg", ".jpeg", ".png"} or a_suf not in {".jpg", ".jpeg", ".png"}:
        raise HTTPException(status_code=400, detail="Both timestamped images must be JPG or PNG.")

    cid = f"chg-{uuid.uuid4().hex[:8]}"
    b_path = settings.uploads_path / f"{cid}_before{b_suf}"
    a_path = settings.uploads_path / f"{cid}_after{a_suf}"
    with b_path.open("wb") as f1:
        shutil.copyfileobj(before_file.file, f1)
    with a_path.open("wb") as f2:
        shutil.copyfileobj(after_file.file, f2)

    b_img = cv2.imread(str(b_path))
    a_img = cv2.imread(str(a_path))
    if b_img is None or a_img is None:
        raise HTTPException(status_code=400, detail="Unable to decode uploaded comparison images.")

    res = compare_before_after(
        b_img, a_img, before_timestamp=before_timestamp, after_timestamp=after_timestamp
    )
    out_name = f"{cid}_change.jpg"
    cv2.imwrite(str(settings.outputs_path / out_name), res.comparison_bgr)

    return {
        "change_id": cid,
        "before_timestamp": before_timestamp,
        "after_timestamp": after_timestamp,
        "before_flood_pct": res.before_flood_pct,
        "after_flood_pct": res.after_flood_pct,
        "flood_delta_pct": res.flood_delta_pct,
        "new_inundation_pct": res.new_inundation_pct,
        "receded_pct": res.receded_pct,
        "ssim_score": res.ssim_score,
        "alignment_method": res.alignment_method,
        "comparison_url": f"/outputs/{out_name}",
    }


@router.get("/geocode/search")
def geocode_search(q: str):
    return nominatim_search(q)


@router.get("/geocode/reverse")
def geocode_reverse(lat: float, lon: float):
    if not (-90.0 <= lat <= 90.0) or not (-180.0 <= lon <= 180.0):
        raise HTTPException(status_code=400, detail="Invalid coordinates.")
    return nominatim_reverse(lat, lon)


@router.get("/route/osrm")
def route_osrm(start_lat: float, start_lon: float, end_lat: float, end_lon: float):
    return osrm_driving_route(start_lat, start_lon, end_lat, end_lon)


@router.patch("/detections/{detection_id}/verify")
def verify_detection(detection_id: str, payload: HumanVerificationUpdate):
    ok = repo.update_detection_verification(
        detection_id, payload.verification_status, payload.operator_notes
    )
    if not ok:
        raise HTTPException(status_code=404, detail="Detection record not found.")
    return {"updated": True, "id": detection_id, "verification_status": payload.verification_status}


@router.patch("/zones/{zone_id}/verify")
def verify_zone(zone_id: str, payload: HumanVerificationUpdate):
    ok = repo.update_zone_verification(
        zone_id, payload.verification_status, payload.operator_notes
    )
    if not ok:
        raise HTTPException(status_code=404, detail="Rescue zone not found.")
    return {"updated": True, "id": zone_id, "verification_status": payload.verification_status}


@router.patch("/resources/{resource_id}/approve")
def approve_resource(resource_id: str, payload: HumanVerificationUpdate):
    ok = repo.update_resource_approval(
        resource_id, payload.verification_status, payload.operator_notes
    )
    if not ok:
        raise HTTPException(status_code=404, detail="Resource line not found.")
    return {"updated": True, "id": resource_id, "approval_status": payload.verification_status}


@router.get("/jobs/{job_id}/reports/pdf")
def download_pdf_report(job_id: str):
    job = repo.get_job(job_id)
    if not job or job.status != "completed":
        raise HTTPException(status_code=404, detail="Completed assessment job not found.")
    pdf_bytes = build_assessment_pdf(
        job=job,
        metrics=repo.get_flood_metrics(job_id),
        zones=repo.list_rescue_zones(job_id),
        routes=repo.list_routes(job_id),
        resources=repo.list_resources(job_id),
        agent_logs=repo.list_agent_runs(job_id),
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="floodguard_{job_id}_report.pdf"'},
    )


@router.get("/jobs/{job_id}/reports/csv")
def download_csv_report(job_id: str):
    job = repo.get_job(job_id)
    if not job or job.status != "completed":
        raise HTTPException(status_code=404, detail="Completed assessment job not found.")
    csv_text = build_detections_csv(job, repo.list_detections(job_id))
    return Response(
        content=csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="floodguard_{job_id}_detections.csv"'},
    )


@router.get("/jobs/{job_id}/reports/geojson")
def download_geojson_report(job_id: str):
    job = repo.get_job(job_id)
    if not job or job.status != "completed":
        raise HTTPException(status_code=404, detail="Completed assessment job not found.")
    geo = build_geojson_bundle(
        job,
        repo.get_flood_metrics(job_id),
        repo.list_rescue_zones(job_id),
        repo.list_routes(job_id),
    )
    return Response(
        content=json.dumps(geo, indent=2),
        media_type="application/geo+json",
        headers={"Content-Disposition": f'attachment; filename="floodguard_{job_id}_spatial.geojson"'},
    )


@router.get("/jobs/{job_id}/reports/annotated")
def download_annotated_media(job_id: str):
    job = repo.get_job(job_id)
    if not job or not job.annotated_url:
        raise HTTPException(status_code=404, detail="Annotated media not found.")
    fpath = settings.outputs_path / Path(job.annotated_url).name
    if not fpath.exists():
        raise HTTPException(status_code=404, detail="Annotated media file missing.")
    return FileResponse(path=str(fpath), filename=fpath.name)
