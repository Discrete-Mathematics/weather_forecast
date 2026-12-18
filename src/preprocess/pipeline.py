"""Missing-value handling, daily aggregation, scaling and sequence building."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import CENTER_STATION, HORIZON, LOOKBACK, TARGETS
from src.models.features import InteractionFeatureBuilder


@dataclass
class SequenceBundle:
    x: np.ndarray
    y: np.ndarray
    times: np.ndarray
    feature_cols: list[str]
    target_cols: list[str]
    scaler_x: StandardScaler
    scaler_y: StandardScaler
    daily: pd.DataFrame


class PreprocessPipeline:
    def __init__(self, lookback: int = LOOKBACK, horizon: int = HORIZON) -> None:
        self.lookback = lookback
        self.horizon = horizon
        self.feat = InteractionFeatureBuilder()

    def to_daily(self, panel: pd.DataFrame) -> pd.DataFrame:
        panel = panel.copy()
        panel.index = pd.to_datetime(panel.index)
        numeric = panel.select_dtypes(include=[np.number]).columns.tolist()
        keep = [c for c in numeric if c not in {"latitude", "longitude"}]
        frames = []
        for station, g in panel.groupby("station"):
            daily = g[keep].resample("1D").mean()
            lat = g["latitude"].iloc[0]
            lon = g["longitude"].iloc[0]
            daily["station"] = station
            daily["latitude"] = lat
            daily["longitude"] = lon
            frames.append(daily)
        return pd.concat(frames).sort_index()

    def clean_station(self, df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        num_cols = out.select_dtypes(include=[np.number]).columns
        out[num_cols] = out[num_cols].interpolate(limit_direction="both")
        out[num_cols] = out[num_cols].ffill().bfill()
        return self.feat.transform(out)

    def make_spatial_table(self, daily: pd.DataFrame) -> pd.DataFrame:
        """Pivot stations into a single wide table aligned on dates."""
        pieces = []
        for station, g in daily.groupby("station"):
            g = self.clean_station(g)
            feat_cols = self.feat.feature_columns(g)
            wide = g[feat_cols].copy()
            if station == CENTER_STATION:
                wide = wide.add_prefix(f"{station}__")
                # Keep raw target names from the center station for y.
                for target in TARGETS:
                    src = f"{station}__{target}"
                    if src in wide.columns:
                        wide[target] = wide[src]
            else:
                # Neighbor stations contribute a compact spatial subset.
                keep = [
                    c
                    for c in feat_cols
                    if c
                    in {
                        "wave_height",
                        "wind_speed_10m",
                        "sea_surface_temperature",
                        "ocean_current_velocity",
                        "pressure_msl",
                        "temperature_2m",
                        "interact_wind_wave",
                        "interact_storm",
                        "current_dir_sin",
                        "current_dir_cos",
                        "wave_dir_sin",
                        "wave_dir_cos",
                    }
                ]
                wide = g[keep].add_prefix(f"{station}__")
            lat = float(g["latitude"].iloc[0])
            lon = float(g["longitude"].iloc[0])
            wide[f"{station}__lat"] = lat
            wide[f"{station}__lon"] = lon
            pieces.append(wide)
        table = pieces[0]
        for extra in pieces[1:]:
            table = table.join(extra, how="inner")
        table = table.replace([np.inf, -np.inf], np.nan).dropna()
        nunique = table.nunique()
        const_cols = [c for c in nunique.index if nunique[c] <= 1 and c not in TARGETS]
        if const_cols:
            table = table.drop(columns=const_cols)
        return table

    def build_sequences(
        self,
        table: pd.DataFrame,
        scaler_x: StandardScaler | None = None,
        scaler_y: StandardScaler | None = None,
        fit_scaler: bool = True,
    ) -> SequenceBundle:
        target_cols = [c for c in TARGETS if c in table.columns]
        feature_cols = list(table.columns)
        values_x = table[feature_cols].to_numpy(dtype=np.float32)
        values_y = table[target_cols].to_numpy(dtype=np.float32)

        if fit_scaler or scaler_x is None:
            scaler_x = StandardScaler()
            values_x = scaler_x.fit_transform(values_x)
        else:
            values_x = scaler_x.transform(values_x)
        if fit_scaler or scaler_y is None:
            scaler_y = StandardScaler()
            values_y = scaler_y.fit_transform(values_y)
        else:
            values_y = scaler_y.transform(values_y)

        xs, ys, times = [], [], []
        index = table.index.to_numpy()
        last = len(table) - self.lookback - self.horizon + 1
        for i in range(max(0, last)):
            xs.append(values_x[i : i + self.lookback])
            ys.append(values_y[i + self.lookback : i + self.lookback + self.horizon])
            times.append(index[i + self.lookback])
        return SequenceBundle(
            x=np.asarray(xs, dtype=np.float32),
            y=np.asarray(ys, dtype=np.float32),
            times=np.asarray(times),
            feature_cols=feature_cols,
            target_cols=target_cols,
            scaler_x=scaler_x,
            scaler_y=scaler_y,
            daily=table,
        )
