from __future__ import annotations

from typing import Any, Dict, Optional

import httpx


def fetch_weather_context(lat: Optional[float], lon: Optional[float]) -> Dict[str, Any]:
    """
    Fetch real-time precipitation/weather context from Open-Meteo (free, no key).
    Never fabricates live weather values if coordinates are missing or network is offline.
    """
    if lat is None or lon is None:
        return {
            "source_type": "not_configured",
            "available": False,
            "note": "Coordinates unavailable — weather lookup skipped.",
        }

    url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        "&current=precipitation,rain,weather_code,wind_speed_10m"
        "&daily=precipitation_sum"
        "&forecast_days=1&timezone=auto"
    )
    try:
        with httpx.Client(timeout=4.5) as client:
            resp = client.get(url)
            resp.raise_for_status()
            data = resp.json()
        current = data.get("current", {})
        daily = data.get("daily", {})
        daily_rain = (daily.get("precipitation_sum") or [None])[0]
        return {
            "source_type": "live_api",
            "provider": "Open-Meteo",
            "available": True,
            "current_precipitation_mm": current.get("precipitation"),
            "current_rain_mm": current.get("rain"),
            "wind_speed_kmh": current.get("wind_speed_10m"),
            "daily_precipitation_sum_mm": daily_rain,
            "observed_at": current.get("time"),
        }
    except Exception as exc:
        return {
            "source_type": "not_configured",
            "provider": "Open-Meteo",
            "available": False,
            "note": f"Weather API unreachable ({type(exc).__name__}); assessment relies solely on visual imagery.",
        }
