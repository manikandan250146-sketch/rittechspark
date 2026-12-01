from __future__ import annotations

import threading
import time
from typing import Any, Dict, List

import httpx

_LOCK = threading.Lock()
_LAST_NOMINATIM_TS = 0.0
_CACHE: Dict[str, tuple[float, Any]] = {}
_CACHE_TTL_SEC = 600.0


def _cache_get(key: str) -> Any | None:
    item = _CACHE.get(key)
    if not item:
        return None
    ts, val = item
    if time.time() - ts > _CACHE_TTL_SEC:
        _CACHE.pop(key, None)
        return None
    return val


def _cache_set(key: str, val: Any) -> None:
    if len(_CACHE) > 256:
        _CACHE.clear()
    _CACHE[key] = (time.time(), val)


def _respect_nominatim_rate_limit() -> None:
    global _LAST_NOMINATIM_TS
    with _LOCK:
        elapsed = time.time() - _LAST_NOMINATIM_TS
        if elapsed < 1.05:
            time.sleep(1.05 - elapsed)
        _LAST_NOMINATIM_TS = time.time()


def nominatim_search(query: str, limit: int = 5) -> Dict[str, Any]:
    """Forward geocode via OpenStreetMap Nominatim with caching & rate-limit compliance."""
    q = query.strip()
    if len(q) < 2:
        return {"results": [], "cached": False, "source": "nominatim"}

    ckey = f"search:{q.lower()}:{limit}"
    cached = _cache_get(ckey)
    if cached is not None:
        return {"results": cached, "cached": True, "source": "nominatim"}

    _respect_nominatim_rate_limit()
    try:
        with httpx.Client(timeout=6.0) as client:
            resp = client.get(
                "https://nominatim.openstreetmap.org/search",
                params={"q": q, "format": "jsonv2", "limit": limit, "addressdetails": 1},
                headers={"User-Agent": "FloodGuardAI-DisasterOps/1.0"},
            )
            resp.raise_for_status()
            rows = resp.json()

        results: List[Dict[str, Any]] = [
            {
                "display_name": r.get("display_name", ""),
                "lat": float(r["lat"]),
                "lon": float(r["lon"]),
                "type": r.get("type", "place"),
            }
            for r in rows
            if "lat" in r and "lon" in r
        ]
        _cache_set(ckey, results)
        return {"results": results, "cached": False, "source": "nominatim"}
    except Exception as exc:
        return {"results": [], "cached": False, "source": "nominatim", "error": str(exc)}


def nominatim_reverse(lat: float, lon: float) -> Dict[str, Any]:
    """Reverse geocode valid coordinates to a human-readable address with caching."""
    rlat, rlon = round(lat, 5), round(lon, 5)
    ckey = f"rev:{rlat}:{rlon}"
    cached = _cache_get(ckey)
    if cached is not None:
        return {**cached, "cached": True}

    _respect_nominatim_rate_limit()
    try:
        with httpx.Client(timeout=6.0) as client:
            resp = client.get(
                "https://nominatim.openstreetmap.org/reverse",
                params={"lat": rlat, "lon": rlon, "format": "jsonv2"},
                headers={"User-Agent": "FloodGuardAI-DisasterOps/1.0"},
            )
            resp.raise_for_status()
            data = resp.json()
        payload = {
            "display_name": data.get("display_name") or f"{rlat}, {rlon}",
            "lat": rlat,
            "lon": rlon,
            "source": "nominatim",
            "cached": False,
        }
        _cache_set(ckey, payload)
        return payload
    except Exception as exc:
        return {
            "display_name": f"{rlat}, {rlon} (reverse geocoding unavailable)",
            "lat": rlat,
            "lon": rlon,
            "source": "fallback",
            "cached": False,
            "error": str(exc),
        }


def osrm_driving_route(
    start_lat: float,
    start_lon: float,
    end_lat: float,
    end_lon: float,
) -> Dict[str, Any]:
    """Query public OSRM routing API for estimated road navigation geometry."""
    ckey = f"osrm:{round(start_lat,4)},{round(start_lon,4)}->{round(end_lat,4)},{round(end_lon,4)}"
    cached = _cache_get(ckey)
    if cached is not None:
        return {**cached, "cached": True}

    url = (
        f"https://router.project-osrm.org/route/v1/driving/"
        f"{start_lon},{start_lat};{end_lon},{end_lat}"
    )
    try:
        with httpx.Client(timeout=6.5) as client:
            resp = client.get(
                url,
                params={"overview": "full", "geometries": "geojson", "alternatives": "true"},
                headers={"User-Agent": "FloodGuardAI-DisasterOps/1.0"},
            )
            resp.raise_for_status()
            data = resp.json()

        routes = data.get("routes", [])
        if not routes:
            return {"available": False, "routes": [], "note": "OSRM returned no route."}

        parsed = [
            {
                "distance_km": round(r["distance"] / 1000.0, 2),
                "duration_min": round(r["duration"] / 60.0, 1),
                "geometry": r["geometry"],
                "disclaimer": "Estimated OSRM road route — does not account for real-time floodwater closures.",
            }
            for r in routes[:2]
        ]
        payload = {"available": True, "source": "osrm_live", "routes": parsed, "cached": False}
        _cache_set(ckey, payload)
        return payload
    except Exception as exc:
        return {
            "available": False,
            "source": "osrm_unavailable",
            "routes": [],
            "note": f"OSRM routing unreachable ({type(exc).__name__}); use local NetworkX flood-aware corridors.",
        }
