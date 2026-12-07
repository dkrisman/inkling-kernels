#!/usr/bin/env python3
"""Small command-line weather app (benchmark fixture for an edit task).

Fetches current conditions and a short forecast from the Open-Meteo API for a
city name, and prints them as a table or JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass, asdict
from datetime import datetime

GEOCODE_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"

WEATHER_CODES = {
    0: "clear sky",
    1: "mainly clear",
    2: "partly cloudy",
    3: "overcast",
    45: "fog",
    48: "depositing rime fog",
    51: "light drizzle",
    53: "moderate drizzle",
    55: "dense drizzle",
    61: "slight rain",
    63: "moderate rain",
    65: "heavy rain",
    71: "slight snow",
    73: "moderate snow",
    75: "heavy snow",
    80: "rain showers",
    95: "thunderstorm",
}


@dataclass
class Location:
    name: str
    country: str
    latitude: float
    longitude: float


@dataclass
class Current:
    time: str
    temperature_c: float
    wind_kmh: float
    description: str


@dataclass
class DayForecast:
    date: str
    t_min_c: float
    t_max_c: float
    precipitation_mm: float
    description: str


def fetch_json(url: str, params: dict) -> dict:
    query = urllib.parse.urlencode(params)
    with urllib.request.urlopen(f"{url}?{query}", timeout=10) as resp:
        return json.loads(resp.read().decode())


def geocode(city: str) -> Location:
    data = fetch_json(GEOCODE_URL, {"name": city, "count": 1})
    results = data.get("results") or []
    if not results:
        raise SystemExit(f"no location found for {city!r}")
    r = results[0]
    return Location(r["name"], r.get("country", ""), r["latitude"], r["longitude"])


def describe(code: int) -> str:
    return WEATHER_CODES.get(code, f"code {code}")


def get_weather(loc: Location, days: int) -> tuple[Current, list[DayForecast]]:
    data = fetch_json(FORECAST_URL, {
        "latitude": loc.latitude,
        "longitude": loc.longitude,
        "current_weather": "true",
        "daily": "temperature_2m_min,temperature_2m_max,precipitation_sum,weathercode",
        "forecast_days": days,
        "timezone": "auto",
    })
    cw = data["current_weather"]
    current = Current(cw["time"], cw["temperature"], cw["windspeed"], describe(cw["weathercode"]))
    daily = data["daily"]
    forecast = [
        DayForecast(
            date=daily["time"][i],
            t_min_c=daily["temperature_2m_min"][i],
            t_max_c=daily["temperature_2m_max"][i],
            precipitation_mm=daily["precipitation_sum"][i],
            description=describe(daily["weathercode"][i]),
        )
        for i in range(len(daily["time"]))
    ]
    return current, forecast


def format_table(loc: Location, current: Current, forecast: list[DayForecast]) -> str:
    lines = [
        f"{loc.name}, {loc.country} ({loc.latitude:.2f}, {loc.longitude:.2f})",
        f"Now ({current.time}): {current.temperature_c:.1f} C, wind {current.wind_kmh:.0f} km/h, "
        f"{current.description}",
        "",
        f"{'date':<12} {'min':>6} {'max':>6} {'rain':>7}  conditions",
    ]
    for d in forecast:
        day = datetime.fromisoformat(d.date).strftime("%a %d %b")
        lines.append(f"{day:<12} {d.t_min_c:>5.1f}C {d.t_max_c:>5.1f}C {d.precipitation_mm:>5.1f}mm  {d.description}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Current weather and forecast for a city.")
    ap.add_argument("city", help="city name, e.g. 'Lisbon'")
    ap.add_argument("--days", type=int, default=3, help="forecast days (1-16)")
    ap.add_argument("--json", action="store_true", help="print JSON instead of a table")
    args = ap.parse_args(argv)
    if not 1 <= args.days <= 16:
        ap.error("--days must be between 1 and 16")
    loc = geocode(args.city)
    current, forecast = get_weather(loc, args.days)
    if args.json:
        print(json.dumps({"location": asdict(loc), "current": asdict(current),
                          "forecast": [asdict(d) for d in forecast]}, indent=2))
    else:
        print(format_table(loc, current, forecast))
    return 0


if __name__ == "__main__":
    sys.exit(main())
