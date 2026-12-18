"""File-cached Open-Meteo client. No database is used."""

from __future__ import annotations

import json
import time
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
import requests

from src.config import (
    AIR_HOURLY,
    AIR_QUALITY_API,
    CACHE_TTL_SECONDS,
    DATA_DIR,
    MARINE_API,
    MARINE_HOURLY,
    PAST_DAYS,
    TIMEZONE,
    WEATHER_ARCHIVE,
    WEATHER_FORECAST,
    WEATHER_HOURLY,
)


class OpenMeteoClient:
    def __init__(self, cache_dir: Path | None = None, timeout: int = 90) -> None:
        self.cache_dir = cache_dir or DATA_DIR
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.session = requests.Session()
        self.session.trust_env = False  # local proxy may be down; talk to Open-Meteo directly
        self.session.headers.update({"User-Agent": "dalian-marine-lstm/1.0"})

    def _cache_path(self, name: str) -> Path:
        return self.cache_dir / name

    def _load_cache(self, name: str, ttl: int | None = None) -> dict | None:
        path = self._cache_path(name)
        if not path.exists():
            return None
        if ttl is not None and time.time() - path.stat().st_mtime > ttl:
            return None
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)

    def _save_cache(self, name: str, payload: dict) -> None:
        path = self._cache_path(name)
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    def _get(self, url: str, params: dict, cache_name: str, ttl: int | None = None) -> dict:
        cached = self._load_cache(cache_name, ttl=ttl)
        if cached is not None:
            return cached
        query = urlencode(params, doseq=True)
        resp = self.session.get(f"{url}?{query}", timeout=self.timeout)
        resp.raise_for_status()
        payload = resp.json()
        if payload.get("error"):
            raise RuntimeError(payload.get("reason", "Open-Meteo error"))
        self._save_cache(cache_name, payload)
        return payload

    def _hourly_frame(self, payload: dict, prefix: str = "") -> pd.DataFrame:
        hourly = payload.get("hourly") or {}
        if not hourly or "time" not in hourly:
            return pd.DataFrame()
        df = pd.DataFrame(hourly)
        df["time"] = pd.to_datetime(df["time"])
        df = df.set_index("time").sort_index()
        if prefix:
            df = df.add_prefix(prefix)
        return df

    def _year_slices(self, start: str, end: str) -> list[tuple[str, str]]:
        years = list(range(int(start[:4]), int(end[:4]) + 1))
        slices = []
        for year in years:
            a = f"{year}-01-01" if year != years[0] else start
            b = f"{year}-12-31" if year != years[-1] else end
            slices.append((a, b))
        return slices

    def fetch_weather_history(self, lat: float, lon: float, start: str, end: str, station: str) -> pd.DataFrame:
        frames = []
        for a, b in self._year_slices(start, end):
            params = {
                "latitude": lat,
                "longitude": lon,
                "start_date": a,
                "end_date": b,
                "hourly": ",".join(WEATHER_HOURLY),
                "timezone": TIMEZONE,
            }
            payload = self._get(WEATHER_ARCHIVE, params, f"weather_hist_{station}_{a}_{b}.json")
            frames.append(self._hourly_frame(payload))
        return pd.concat(frames).sort_index()

    def fetch_marine_history(self, lat: float, lon: float, start: str, end: str, station: str) -> pd.DataFrame:
        frames = []
        for a, b in self._year_slices(start, end):
            params = {
                "latitude": lat,
                "longitude": lon,
                "start_date": a,
                "end_date": b,
                "hourly": ",".join(MARINE_HOURLY),
                "timezone": TIMEZONE,
                "cell_selection": "sea",
            }
            payload = self._get(MARINE_API, params, f"marine_hist_{station}_{a}_{b}.json")
            frames.append(self._hourly_frame(payload))
        return pd.concat(frames).sort_index()

    def fetch_air_history(self, lat: float, lon: float, start: str, end: str, station: str) -> pd.DataFrame:
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": start,
            "end_date": end,
            "hourly": ",".join(AIR_HOURLY),
            "timezone": TIMEZONE,
        }
        frames = []
        try:
            for a, b in self._year_slices(start, end):
                year_params = dict(params)
                year_params["start_date"] = a
                year_params["end_date"] = b
                payload = self._get(AIR_QUALITY_API, year_params, f"air_hist_{station}_{a}_{b}.json")
                frames.append(self._hourly_frame(payload))
            return pd.concat(frames).sort_index() if frames else pd.DataFrame()
        except Exception:
            return pd.concat(frames).sort_index() if frames else pd.DataFrame()

    def fetch_weather_forecast(self, lat: float, lon: float, station: str, past_days: int = PAST_DAYS) -> pd.DataFrame:
        params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": ",".join(WEATHER_HOURLY),
            "forecast_days": 7,
            "past_days": past_days,
            "timezone": TIMEZONE,
        }
        payload = self._get(
            WEATHER_FORECAST,
            params,
            f"weather_fc_{station}.json",
            ttl=CACHE_TTL_SECONDS,
        )
        return self._hourly_frame(payload)

    def fetch_marine_forecast(self, lat: float, lon: float, station: str, past_days: int = PAST_DAYS) -> pd.DataFrame:
        params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": ",".join(MARINE_HOURLY),
            "forecast_days": 7,
            "past_days": past_days,
            "timezone": TIMEZONE,
            "cell_selection": "sea",
        }
        payload = self._get(
            MARINE_API,
            params,
            f"marine_fc_{station}.json",
            ttl=CACHE_TTL_SECONDS,
        )
        return self._hourly_frame(payload)

    def fetch_air_forecast(self, lat: float, lon: float, station: str, past_days: int = 7) -> pd.DataFrame:
        params = {
            "latitude": lat,
            "longitude": lon,
            "hourly": ",".join(AIR_HOURLY),
            "forecast_days": 7,
            "past_days": past_days,
            "timezone": TIMEZONE,
        }
        try:
            payload = self._get(
                AIR_QUALITY_API,
                params,
                f"air_fc_{station}.json",
                ttl=CACHE_TTL_SECONDS,
            )
            return self._hourly_frame(payload)
        except Exception:
            return pd.DataFrame()

    def merge_station(
        self,
        weather: pd.DataFrame,
        marine: pd.DataFrame,
        air: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        frames = [weather, marine]
        if air is not None and not air.empty:
            frames.append(air)
        df = frames[0]
        for extra in frames[1:]:
            df = df.join(extra, how="outer")
        return df.sort_index()

    def build_station_history(self, station: str, lat: float, lon: float, start: str, end: str) -> pd.DataFrame:
        weather = self.fetch_weather_history(lat, lon, start, end, station)
        marine = self.fetch_marine_history(lat, lon, start, end, station)
        air = self.fetch_air_history(lat, lon, start, end, station)
        df = self.merge_station(weather, marine, air)
        df["station"] = station
        df["latitude"] = lat
        df["longitude"] = lon
        return df

    def build_station_forecast(self, station: str, lat: float, lon: float, past_days: int = PAST_DAYS) -> pd.DataFrame:
        weather = self.fetch_weather_forecast(lat, lon, station, past_days=past_days)
        marine = self.fetch_marine_forecast(lat, lon, station, past_days=past_days)
        air = self.fetch_air_forecast(lat, lon, station, past_days=min(past_days, 7))
        df = self.merge_station(weather, marine, air)
        df["station"] = station
        df["latitude"] = lat
        df["longitude"] = lon
        return df

    def build_panel_history(self, stations: dict, start: str, end: str) -> pd.DataFrame:
        frames = [
            self.build_station_history(name, meta["lat"], meta["lon"], start, end)
            for name, meta in stations.items()
        ]
        return pd.concat(frames, axis=0).sort_index()

    def build_panel_forecast(self, stations: dict, past_days: int = PAST_DAYS) -> pd.DataFrame:
        frames = [
            self.build_station_forecast(name, meta["lat"], meta["lon"], past_days=past_days)
            for name, meta in stations.items()
        ]
        return pd.concat(frames, axis=0).sort_index()

    def save_panel_csv(self, df: pd.DataFrame, name: str) -> Path:
        path = self.cache_dir / name
        df.to_csv(path, encoding="utf-8")
        return path
