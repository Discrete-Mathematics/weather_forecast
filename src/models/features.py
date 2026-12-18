"""Multivariable interaction features for coupled marine meteorology."""

from __future__ import annotations

import numpy as np
import pandas as pd


class InteractionFeatureBuilder:
    """Construct physically motivated interaction terms.

    The interaction model follows
        y = β0 + Σ β_k x_k + Σ γ_ij (x_i ⊙ x_j) + ε
    where (x_i ⊙ x_j) captures joint wind-wave, storm and thermal effects.
    """

    CORE_COLUMNS = [
        "temperature_2m",
        "relative_humidity_2m",
        "pressure_msl",
        "wind_speed_10m",
        "visibility",
        "precipitation",
        "cloud_cover",
        "wave_height",
        "wave_period",
        "sea_surface_temperature",
        "ocean_current_velocity",
        "sea_level_height_msl",
        "uv_index",
        "pm2_5",
    ]

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        wind = out.get("wind_speed_10m")
        wave = out.get("wave_height")
        current = out.get("ocean_current_velocity")
        pressure = out.get("pressure_msl")
        humidity = out.get("relative_humidity_2m")
        vis = out.get("visibility")
        sst = out.get("sea_surface_temperature")
        air = out.get("temperature_2m")
        tide = out.get("sea_level_height_msl")

        if wind is not None and wave is not None:
            out["interact_wind_wave"] = wind * wave
        if wind is not None and current is not None:
            out["interact_wind_current"] = wind * current
        if pressure is not None:
            out["pressure_anomaly"] = pressure - pressure.rolling(24, min_periods=4).mean()
            out["pressure_drop"] = (-out["pressure_anomaly"]).clip(lower=0)
            if wind is not None:
                out["interact_storm"] = out["pressure_drop"] * wind
        if sst is not None and air is not None and wind is not None:
            out["air_sea_gap"] = (sst - air).abs()
            out["interact_thermal"] = out["air_sea_gap"] * wind
        if humidity is not None and vis is not None:
            vis_norm = vis / 20000.0
            out["fog_proxy"] = humidity * (1.0 - vis_norm.clip(0, 1))
        if tide is not None:
            out["tide_anomaly"] = (tide - tide.rolling(24, min_periods=4).mean()).abs()

        out = self._cyclic(out, "wind_direction_10m", "wind_dir")
        out = self._cyclic(out, "wave_direction", "wave_dir")
        out = self._cyclic(out, "ocean_current_direction", "current_dir")
        return out

    @staticmethod
    def _cyclic(df: pd.DataFrame, src: str, prefix: str) -> pd.DataFrame:
        if src not in df.columns:
            return df
        rad = np.deg2rad(df[src].astype(float))
        df[f"{prefix}_sin"] = np.sin(rad)
        df[f"{prefix}_cos"] = np.cos(rad)
        return df

    def feature_columns(self, df: pd.DataFrame) -> list[str]:
        blocked = {
            "station",
            "latitude",
            "longitude",
            "wind_direction_10m",
            "wave_direction",
            "ocean_current_direction",
        }
        cols = []
        for col in df.columns:
            if col in blocked:
                continue
            if pd.api.types.is_numeric_dtype(df[col]):
                cols.append(col)
        return cols
