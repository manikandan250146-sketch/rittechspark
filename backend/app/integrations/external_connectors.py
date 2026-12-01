from __future__ import annotations

from typing import Any, Dict, List

from app.config import settings


def get_external_connectors_status() -> List[Dict[str, Any]]:
    """
    Report honest configuration & availability status of external satellite/geospatial feeds.
    Never fabricates live satellite or fire observations.
    """
    sentinel_ok = bool(settings.sentinel_hub_client_id and settings.sentinel_hub_client_secret)
    firms_ok = bool(settings.nasa_firms_map_key)
    bhuvan_ok = bool(settings.bhuvan_api_key)

    return [
        {
            "id": "sentinel1_sar",
            "name": "Copernicus Sentinel-1 SAR",
            "category": "Satellite Flood Mapping",
            "source_type": "live_api" if sentinel_ok else "not_configured",
            "configured": sentinel_ok,
            "description": "All-weather C-band SAR backscatter water extent ingestion (OAuth2 Copernicus/Sentinel Hub).",
            "requirements": "Set SENTINEL_HUB_CLIENT_ID and SENTINEL_HUB_CLIENT_SECRET in backend/.env",
        },
        {
            "id": "nasa_firms",
            "name": "NASA FIRMS Active Fire API",
            "category": "Thermal / Wildfire Observations",
            "source_type": "live_api" if firms_ok else "not_configured",
            "configured": firms_ok,
            "description": "MODIS/VIIRS near-real-time thermal hotspot CSV feed for planned Wildfire module.",
            "requirements": "Set NASA_FIRMS_MAP_KEY in backend/.env",
        },
        {
            "id": "isro_bhuvan",
            "name": "ISRO / Bhuvan Geospatial Services",
            "category": "Regional GIS & Elevation",
            "source_type": "live_api" if bhuvan_ok else "not_configured",
            "configured": bhuvan_ok,
            "description": "OGC WMS/WMTS flood hazard & base layers (subject to Bhuvan API authorization).",
            "requirements": "Set BHUVAN_API_KEY in backend/.env",
        },
        {
            "id": "openstreetmap_overpass",
            "name": "OpenStreetMap Overpass API",
            "category": "Roads, Hospitals & Shelters",
            "source_type": "live_api",
            "configured": True,
            "description": "Queries road topology and emergency facilities around georeferenced AOIs with offline fallback.",
            "requirements": "No API key required; falls back to labeled sample_dataset/simulated_fallback when offline.",
        },
        {
            "id": "open_meteo",
            "name": "Open-Meteo Precipitation API",
            "category": "Weather & Rainfall Context",
            "source_type": "live_api",
            "configured": True,
            "description": "Real-time precipitation & daily rainfall context for georeferenced assessments.",
            "requirements": "No API key required; gracefully skipped when offline or image lacks GPS.",
        },
    ]
