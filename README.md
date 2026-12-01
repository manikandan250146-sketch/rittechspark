# FLOODGUARD AI — Agentic Disaster Assessment & Emergency Response Platform

FLOODGUARD AI is a full-stack disaster intelligence and emergency response decision-support platform focused on a working **Flood Detection & Rescue Assessment MVP**. It combines YOLOv8 object detection and tracking, multi-cue OpenCV floodwater segmentation, before/after change detection, OpenStreetMap critical-infrastructure intersection, flood-aware routing, an 8-agent deterministic orchestrator, and downloadable PDF/CSV/GeoJSON/annotated media reports.

---

## 1. Project Overview & Implemented Features

### Active MVP: Flood Detection & Rescue Assessment
- **Computer Vision & Video Pipeline (`backend/app/vision/`)**:
  - **Object Detection & Tracking**: Ultralytics YOLOv8 (`yolov8n.pt`, with optional `yolov8s-worldv2.pt` open-vocabulary support) detecting people and vehicles across images and sampled video frames (`track_id` deduplication).
  - **Multi-Cue Floodwater Segmentation**: Deterministic OpenCV HSV/LAB chromaticity + Sobel local-texture smoothness segmentation extracting floodwater coverage `%`, polygon count, and GeoJSON boundaries.
  - **Flood Change Intelligence**: ORB + RANSAC homography alignment + SSIM structural similarity + newly inundated vs. receded flood masks for timestamped before/after image pairs (`/api/analyze/change` and `/api/analyze/upload`).
  - **Strict EXIF Geolocation**: Extracts real GPS IFD tags via Pillow/`piexif`; never fabricates GPS coordinates for unlocated media.
- **8-Agent Orchestrator (`backend/app/agents/`)**:
  1. `VisionAgent` — Detection, tracking, flood segmentation, annotated media export
  2. `GeospatialAgent` — EXIF/AOI provenance validation, OSM Overpass + Open-Meteo lookup
  3. `FloodAssessmentAgent` — Deterministic flood severity score (`LOW`–`CRITICAL`) and area estimation (when georeferenced)
  4. `InfrastructureAgent` — Road-flood GeoJSON overlap & critical facility impact (`hospital`, `school`, `bridge`, `shelter`, `power_substation`)
  5. `RiskAssessmentAgent` — 2x2 sector Rescue Priority Scoring (0–100) with explicit evidence and uncertainty
  6. `RescuePlanningAgent` — NetworkX Dijkstra safe evacuation corridors & human approval gates
  7. `ResourceAllocationAgent` — Precautionary boat, vehicle, medical kit, drone, and shelter estimates with depot gap analysis
  8. `ReportGenerationAgent` — Auditable PDF/CSV/GeoJSON/annotated media export manifest
- **Six Innovative Functional Modules**:
  1. **Survivor Last-Seen Tracker** (`backend/app/modules/survivor_tracker.py`) — Tracks first/last-seen timestamps, frames, confidence, and valid GPS (only when metadata supports it).
  2. **Flood Change Intelligence** (`backend/app/vision/before_after.py`) — Timestamped before/after alignment and inundation delta visualization.
  3. **Critical Infrastructure Impact** (`backend/app/integrations/openstreetmap.py`) — Shapely spatial intersection of flood polygons with hospitals, schools, bridges, shelters, and power substations.
  4. **Dynamic Rescue Replanner** (`/api/jobs/{id}/replan-routes`) — Persists operator-verified road closures (`verified_blocked` / `verified_clear`) and recalculates shortest safe routes.
  5. **Evidence & Trust Engine** — Exposes evidence, timestamps, confidence, data source provenance, reasoning formulas, uncertainty, and operator verification controls.
  6. **Cross-Source Verification** (`backend/app/modules/cross_source.py`) — Flags conflicts or gaps across imagery, rainfall telemetry, OSM topology, and Sentinel-1 config.
- **Command-Center Web Interface (`frontend/src/`)**:
  - 10 pages: Command Center (GIS centerpiece + collapsible Intel Panel + interactive KPI ribbon + charts + mission timeline), Disaster Map (Locate Me GPS, Nominatim search/reverse geocode, OSRM routing, marker clustering, layer toggles), Image & Video Analysis (drag-and-drop, preview, change comparison), AI Detection Results, Flood Severity, Agent Control Room, Rescue Operations, Resource Management, Disaster Reports, and System Settings.
  - English & Tamil (`EN` / `தமிழ்`) toggle, Dark & Light themes, responsive sidebar/drawer, and keyboard-accessible controls.

---

## 2. System Architecture

```
promt waR/
├── backend/
│   ├── app/
│   │   ├── main.py                  # FastAPI entrypoint, static media mounts, lifespan
│   │   ├── config.py                # Pydantic settings (.env), safe public config masking
│   │   ├── api/routes.py            # REST endpoints (upload, samples, jobs, replan, geocode, reports)
│   │   ├── db/                      # SQLite schema & repository (PostGIS-ready structure)
│   │   ├── vision/                  # YOLO detector, flood segmenter, before/after, EXIF GPS, video export
│   │   ├── agents/                  # 8 specialized agents + DisasterOrchestrator
│   │   ├── modules/                 # Survivor tracker & Cross-source verification engine
│   │   ├── integrations/            # OSM Overpass + Dijkstra, Open-Meteo, Nominatim/OSRM, SAR/FIRMS/Bhuvan stubs
│   │   ├── disasters/registry.py    # Modular disaster registry (Flood active; EQ/Landslide/Wildfire planned)
│   │   └── reports/                 # ReportLab PDF, CSV, and GeoJSON exporters
│   ├── tests/test_floodguard.py     # Unit & integration test suite (7 tests)
│   ├── requirements.txt
│   └── .env.example
└── frontend/
    ├── src/
    │   ├── api/client.ts            # Typed FastAPI REST client
    │   ├── i18n/translations.ts     # English / Tamil translations
    │   ├── components/              # Sidebar, TopBar, LeafletMap, Badges
    │   └── pages/                   # 10 lazy-loaded dashboard pages
    └── package.json
```

---

## 3. Technology Stack
- **Backend**: Python 3.14, FastAPI, Uvicorn, Pydantic v2, SQLite3, httpx, Shapely, NetworkX, ReportLab
- **AI / Computer Vision**: Ultralytics YOLOv8, PyTorch, OpenCV, scikit-image, Pillow, piexif, imageio-ffmpeg
- **Frontend**: React 18, TypeScript, Vite, Tailwind CSS, Leaflet, Recharts, Lucide Icons

---

## 4. Setup & Run Instructions

### Backend
```powershell
cd backend
copy .env.example .env
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

### Frontend
```powershell
cd frontend
npm install
npm run dev
```
Open **http://127.0.0.1:5173/** in your browser.

### Verification Tests
```powershell
$env:PYTHONPATH='backend'
backend\.venv\Scripts\pytest.exe backend\tests\test_floodguard.py -v
```

---

## 5. Honest Scope, Unimplemented Placeholders & Limitations
- **Unimplemented Disaster Modules**: `earthquake`, `landslide`, and `wildfire` exist in `backend/app/disasters/registry.py` as `planned_module` architectural slots only (`implemented: false`) and are explicitly rejected with HTTP 400 if submitted for inference.
- **External Integrations Without Credentials**: Copernicus Sentinel-1 SAR, NASA FIRMS, and ISRO Bhuvan require API credentials in `backend/.env` and honestly report `not_configured` until supplied. No Firebase project/credentials exist in this workspace, so FastAPI + SQLite handles persistence locally.
- **Vision & Optical Limitations**:
  - Standard `yolov8n.pt` detects COCO classes (people, cars, buses, trucks, boats) reliably on standard angles; overhead nadir drone/satellite angles can have lower recall, and `yolov8n.pt` does not natively classify `building`/`road`/`bridge`/`debris` without open-vocabulary or fine-tuned weights.
  - Optical HSV/LAB flood segmentation cannot penetrate cloud cover or dense canopy and can confuse dark shadows or wet asphalt with standing water.
  - Water depth is not directly measurable from 2D RGB imagery.
- **Operational Safeguards**:
  - Detected people counts are **AI candidate estimates**, never verified casualty counts.
  - Unlocated imagery remains in `unlocated_pixel_space` without fabricated GPS coordinates.
  - No automated emergency dispatch occurs; all rescue priorities, routes, and resource allocations require human verification.
