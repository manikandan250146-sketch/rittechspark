from __future__ import annotations

import asyncio
import json
from pathlib import Path

import cv2
import httpx
import numpy as np

from app.agents.orchestrator import DisasterOrchestrator
from app.config import settings
from app.db.database import init_db
from app.db.repository import FloodGuardRepository, utc_now_iso
from app.disasters.registry import get_disaster_module, list_disaster_modules
from app.integrations.openstreetmap import assess_roads_and_compute_routes, fetch_osm_context
from app.main import app
from app.reports.exporters import build_detections_csv, build_geojson_bundle
from app.reports.pdf_generator import build_assessment_pdf
from app.sample_builder import ensure_sample_dataset
from app.schemas.models import AnalysisJobSummary
from app.vision.before_after import compare_before_after
from app.vision.exif_geo import extract_exif_metadata, resolve_location_provenance
from app.vision.flood_segmenter import FloodSegmenter, polygons_px_to_geojson


def test_disaster_registry_honesty():
    modules = {m.id: m for m in list_disaster_modules()}
    assert modules["flood"].implemented is True
    assert modules["flood"].status == "active_mvp"
    for planned in ("earthquake", "landslide", "wildfire"):
        assert modules[planned].implemented is False
        assert modules[planned].status == "planned_module"
    assert get_disaster_module("flood").implemented is True


def test_exif_never_invents_gps(tmp_path: Path):
    plain_img = tmp_path / "plain.jpg"
    arr = np.full((240, 320, 3), 120, dtype=np.uint8)
    cv2.imwrite(str(plain_img), arr)

    meta = extract_exif_metadata(plain_img)
    assert meta["has_gps"] is False
    assert meta["latitude"] is None
    assert meta["longitude"] is None
    assert meta["location_provenance"] == "unlocated_pixel_space"

    lat, lon, prov = resolve_location_provenance(None, None, None, None)
    assert lat is None and lon is None and prov == "unlocated_pixel_space"


def test_flood_segmentation_and_before_after():
    seg = FloodSegmenter()
    dry = np.full((360, 480, 3), (55, 95, 50), dtype=np.uint8)  # vegetation green
    # Add texture so it is clearly non-water
    rng = np.random.default_rng(7)
    dry = np.clip(dry.astype(np.int16) + rng.integers(-35, 36, size=dry.shape), 0, 255).astype(np.uint8)

    flooded = dry.copy()
    cv2.rectangle(flooded, (60, 90), (420, 310), (88, 118, 134), -1)  # muddy water smooth patch

    dry_res = seg.segment(dry)
    flood_res = seg.segment(flooded)

    assert flood_res.flood_coverage_pct > dry_res.flood_coverage_pct + 20.0
    assert flood_res.water_polygon_count >= 1

    ba = compare_before_after(dry, flooded, seg)
    assert ba.flood_delta_pct > 20.0
    assert ba.comparison_bgr.shape[1] > flooded.shape[1]


def test_geospatial_routing_and_unlocated_guard():
    # Unlocated media must never generate synthetic road routes
    unloc = assess_roads_and_compute_routes(
        None,
        None,
        {"nodes": {}, "roads": [], "facilities": []},
        {"type": "FeatureCollection", "features": []},
        40.0,
        "unlocated_pixel_space",
    )
    assert unloc["routes"] == []
    assert unloc["blocked_roads_count"] == 0

    # Sample AOI topology + flood polygon intersection
    osm = fetch_osm_context(13.0067, 80.2206, prefer_sample=True)
    assert osm["source_type"] == "sample_dataset"
    assert len(osm["roads"]) >= 6
    assert len(osm["facilities"]) >= 2

    flood_geo = polygons_px_to_geojson(
        [[(540, 280), (740, 280), (740, 440), (540, 440)]],
        1280,
        720,
        13.0067,
        80.2206,
        1200.0,
        "sample_dataset",
    )
    routed = assess_roads_and_compute_routes(
        13.0067,
        80.2206,
        osm,
        flood_geo,
        35.0,
        "sample_dataset",
    )
    assert len(routed["routes"]) >= 1
    assert routed["blocked_roads_count"] + routed["caution_roads_count"] + routed["accessible_roads_count"] == len(osm["roads"])


def test_full_orchestrator_and_reports(tmp_path: Path, monkeypatch):
    # Mock external weather HTTP call so tests never wait on outbound network
    monkeypatch.setattr(
        "app.integrations.weather.fetch_weather_context",
        lambda lat, lon: {
            "source_type": "not_configured",
            "provider": "Open-Meteo (mocked in unit test)",
            "available": False,
            "note": "Mocked offline weather in test suite.",
        },
    )

    db_file = tmp_path / "test_fg.db"
    init_db(db_file)
    repo = FloodGuardRepository(db_file)
    ensure_sample_dataset()

    sample_img = settings.samples_path / "sample_flood_urban.jpg"
    before_img = settings.samples_path / "sample_before_urban.jpg"

    job_id = "fg-test001"
    now = utc_now_iso()
    repo.create_job(
        AnalysisJobSummary(
            id=job_id,
            created_at=now,
            updated_at=now,
            filename="sample_flood_urban.jpg",
            media_type="image",
            disaster_type="flood",
            source_type="sample_dataset",
            status="queued",
            progress_pct=0,
            current_stage="init",
            location_provenance="sample_dataset",
            latitude=13.0067,
            longitude=80.2206,
        )
    )

    orch = DisasterOrchestrator(repo)
    summary = orch.run_pipeline(
        job_id=job_id,
        file_path=sample_img,
        before_path=before_img,
        user_lat=13.0067,
        user_lon=80.2206,
        is_sample=True,
    )

    job = repo.get_job(job_id)
    assert job is not None
    assert job.status == "completed"
    assert job.location_provenance == "exif_gps"
    assert summary["flood_coverage_pct"] > 5.0

    agent_runs = repo.list_agent_runs(job_id)
    assert len(agent_runs) == 8
    assert [a.step_order for a in agent_runs] == list(range(1, 9))

    zones = repo.list_rescue_zones(job_id)
    assert len(zones) == 4
    assert repo.update_zone_verification(zones[0].id, "verified_by_operator", "Confirmed sector")

    metrics = repo.get_flood_metrics(job_id)
    routes = repo.list_routes(job_id)
    resources = repo.list_resources(job_id)
    detections = repo.list_detections(job_id)

    pdf_bytes = build_assessment_pdf(job, metrics, zones, routes, resources, agent_runs)
    assert pdf_bytes[:4] == b"%PDF"

    csv_text = build_detections_csv(job, detections)
    assert "location_provenance" in csv_text

    geo = build_geojson_bundle(job, metrics, zones, routes)
    assert geo["type"] == "FeatureCollection"
    assert len(geo["features"]) >= 1


def test_api_endpoints_reject_unimplemented_modules(monkeypatch):
    init_db()
    ensure_sample_dataset()

    monkeypatch.setattr(
        "app.integrations.geocoding_routing.nominatim_search",
        lambda q, limit=5: {
            "results": [{"display_name": "Chennai, India", "lat": 13.0827, "lon": 80.2707, "type": "city"}],
            "cached": True,
            "source": "nominatim_mock",
        },
    )

    async def _run():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            for path in ("/api/health", "/api/disasters", "/api/integrations/status", "/api/settings", "/api/samples", "/api/jobs"):
                r = await client.get(path)
                assert r.status_code == 200, f"{path} returned {r.status_code}: {r.text}"

            r_health = await client.get("/api/health")
            assert r_health.json()["active_disaster_mvp"] == "flood"

            r_geo = await client.get("/api/geocode/search?q=Chennai")
            assert r_geo.status_code == 200
            assert len(r_geo.json()["results"]) == 1

            # Reject planned disaster module with 400
            resp = await client.post(
                "/api/analyze/upload",
                files={"file": ("test.jpg", b"fakejpegdata", "image/jpeg")},
                data={"disaster_type": "earthquake"},
            )
            assert resp.status_code == 400

    asyncio.run(_run())


def test_six_new_modules_integration(tmp_path: Path):
    from app.integrations.openstreetmap import evaluate_infrastructure_impact
    from app.modules.cross_source import evaluate_cross_source_consistency
    from app.modules.survivor_tracker import build_survivor_tracks
    from app.schemas.models import DetectionRecord

    # 1. Survivor Last-Seen Tracker (must withhold GPS on unlocated media)
    dets = [
        DetectionRecord(
            id="d1",
            job_id="j1",
            frame_index=0,
            timestamp_sec=0.0,
            track_id=7,
            class_name="person",
            category="person",
            confidence=0.88,
            bbox=[100, 100, 140, 180],
            near_floodwater=True,
        ),
        DetectionRecord(
            id="d2",
            job_id="j1",
            frame_index=3,
            timestamp_sec=3.0,
            track_id=7,
            class_name="person",
            category="person",
            confidence=0.91,
            bbox=[110, 105, 150, 185],
            near_floodwater=True,
        ),
    ]
    unloc_tracks = build_survivor_tracks(
        "j1",
        dets,
        img_width=1280,
        img_height=720,
        latitude=None,
        longitude=None,
        aoi_radius_m=1200.0,
        location_provenance="unlocated_pixel_space",
        media_type="video",
    )
    assert len(unloc_tracks) == 1
    assert unloc_tracks[0].observation_count == 2
    assert unloc_tracks[0].first_seen_sec == 0.0
    assert unloc_tracks[0].last_seen_sec == 3.0
    assert unloc_tracks[0].latitude is None

    # 2. Critical Infrastructure Impact (includes hospital, school, bridge, power_substation)
    osm = fetch_osm_context(13.0067, 80.2206, prefer_sample=True)
    kinds = {f["kind"] for f in osm["facilities"]}
    assert {"hospital", "school", "bridge", "power_substation"}.issubset(kinds)

    flood_geo = polygons_px_to_geojson(
        [[(400, 200), (900, 200), (900, 600), (400, 600)]],
        1280,
        720,
        13.0067,
        80.2206,
        1200.0,
        "sample_dataset",
    )
    impacts = evaluate_infrastructure_impact(
        "j1", osm["facilities"], flood_geo, "sample_dataset", "sample_dataset"
    )
    assert len(impacts) >= 4
    assert any(i.impact_status in ("intersecting_flood", "near_flood_zone") for i in impacts)

    # 3. Dynamic Rescue Replanner excludes verified_blocked roads
    first_road = osm["roads"][0]
    replanned = assess_roads_and_compute_routes(
        13.0067,
        80.2206,
        osm,
        flood_geo,
        30.0,
        "sample_dataset",
        road_overrides={first_road["id"]: {"status": "verified_blocked"}},
    )
    assert replanned["blocked_roads_count"] >= 1

    # 4. Cross-Source Verification detects conflict when flood is high & rain is 0
    checks = evaluate_cross_source_consistency(
        job_id="j1",
        flood_coverage_pct=42.0,
        segmentation_confidence=0.81,
        location_provenance="sample_dataset",
        osm_source_type="sample_dataset",
        road_overlap_pct=25.0,
        blocked_roads_count=2,
        weather={"available": True, "daily_precipitation_sum_mm": 0.0},
        media_type="image",
        has_before_after=True,
    )
    assert any(c.status == "conflict_detected" for c in checks)

