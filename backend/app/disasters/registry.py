from __future__ import annotations

from typing import Dict, List
from app.schemas.models import DisasterModuleInfo, DisasterType


DISASTER_MODULES: Dict[DisasterType, DisasterModuleInfo] = {
    "flood": DisasterModuleInfo(
        id="flood",
        name="Flood Detection & Rescue Assessment",
        implemented=True,
        status="active_mvp",
        summary=(
            "Full end-to-end computer vision, multi-cue OpenCV floodwater segmentation, "
            "before/after comparison, geospatial routing, and 8-agent rescue assessment pipeline."
        ),
        supported_capabilities=[
            "YOLO / YOLO-World object detection & multi-frame tracking",
            "OpenCV floodwater segmentation & polygon extraction",
            "Before/after image alignment & inundation delta",
            "Road accessibility & flood-aware A* / Dijkstra routing",
            "8-agent assessment orchestration & PDF/CSV/GeoJSON reporting",
        ],
        limitations=[
            "Optical water segmentation cannot penetrate dense cloud cover or tree canopy.",
            "Water depth is inferred as a visual risk proxy unless paired with external DEM/gauge data.",
            "Object counts are AI candidate detections, never verified casualty figures.",
        ],
    ),
    "earthquake": DisasterModuleInfo(
        id="earthquake",
        name="Earthquake Structural Damage Assessment",
        implemented=False,
        status="planned_module",
        summary=(
            "Architectural module slot for seismic building-collapse segmentation, crack detection, "
            "and USGS ShakeMap ingestion. Not active in the current Flood MVP."
        ),
        supported_capabilities=[],
        limitations=[
            "Not implemented in MVP — requires fine-tuned building damage datasets (e.g., xBD) and seismic telemetry.",
        ],
    ),
    "landslide": DisasterModuleInfo(
        id="landslide",
        name="Landslide & Slope Failure Detection",
        implemented=False,
        status="planned_module",
        summary=(
            "Architectural module slot for terrain scar detection, DEM slope instability overlay, "
            "and corridor blockage estimation. Not active in the current Flood MVP."
        ),
        supported_capabilities=[],
        limitations=[
            "Not implemented in MVP — requires elevation DEM models and multi-spectral landslide training data.",
        ],
    ),
    "wildfire": DisasterModuleInfo(
        id="wildfire",
        name="Wildfire Perimeter & Thermal Assessment",
        implemented=False,
        status="planned_module",
        summary=(
            "Architectural module slot for smoke/flame segmentation paired with NASA FIRMS hotspots. "
            "Not active in the current Flood MVP."
        ),
        supported_capabilities=[],
        limitations=[
            "Not implemented in MVP — NASA FIRMS connector stub exists, but optical fire vision models are not enabled.",
        ],
    ),
}


def list_disaster_modules() -> List[DisasterModuleInfo]:
    return list(DISASTER_MODULES.values())


def get_disaster_module(disaster_type: DisasterType) -> DisasterModuleInfo:
    return DISASTER_MODULES[disaster_type]
