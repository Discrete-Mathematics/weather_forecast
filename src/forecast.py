"""Realtime 7-day inference using cached Open-Meteo data and a trained LSTM."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

from src.config import (
    CENTER_STATION,
    CHECKPOINT_DIR,
    HORIZON,
    LOOKBACK,
    PAST_DAYS,
    RESULT_DIR,
    STATIONS,
    TARGETS,
)
from src.collect.open_meteo import OpenMeteoClient
from src.models.lstm_st import SpatioTemporalLSTM
from src.models.risk import MarineRiskAssessor
from src.preprocess.pipeline import PreprocessPipeline


def load_artifacts(ckpt_dir: Path | None = None) -> dict:
    ckpt_dir = ckpt_dir or CHECKPOINT_DIR
    model_path = ckpt_dir / "st_lstm.pt"
    meta_path = ckpt_dir / "meta.json"
    if not model_path.exists() or not meta_path.exists():
        raise FileNotFoundError("未找到训练好的模型，请先运行 python experiments/train.py")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    scaler_x = joblib.load(ckpt_dir / "scaler_x.pkl")
    scaler_y = joblib.load(ckpt_dir / "scaler_y.pkl")
    model = SpatioTemporalLSTM(
        input_size=meta["input_size"],
        hidden_size=meta["hidden_size"],
        num_layers=meta["num_layers"],
        horizon=meta["horizon"],
        n_targets=meta["n_targets"],
        dropout=meta["dropout"],
    )
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    return {
        "model": model,
        "meta": meta,
        "scaler_x": scaler_x,
        "scaler_y": scaler_y,
    }


def predict_next_week(artifacts: dict | None = None) -> dict:
    artifacts = artifacts or load_artifacts()
    client = OpenMeteoClient()
    panel = client.build_panel_forecast(STATIONS, past_days=PAST_DAYS)
    pipe = PreprocessPipeline(lookback=LOOKBACK, horizon=HORIZON)
    daily = pipe.to_daily(panel)
    table = pipe.make_spatial_table(daily)
    today = pd.Timestamp.now(tz="Asia/Shanghai").tz_localize(None).normalize()
    table = table[table.index <= today]
    feature_cols = artifacts["meta"]["feature_cols"]
    target_cols = artifacts["meta"]["target_cols"]
    for col in feature_cols:
        if col not in table.columns:
            table[col] = 0.0
    table = table[feature_cols]
    if len(table) == 0:
        raise RuntimeError("实时样本为空，无法构成 LSTM 输入窗口")
    if len(table) < LOOKBACK:
        reps = LOOKBACK - len(table)
        head = pd.concat([table.iloc[[0]]] * reps, ignore_index=False)
        head.index = pd.date_range(table.index[0] - pd.Timedelta(days=reps), periods=reps, freq="D")
        table = pd.concat([head, table])

    window = table.iloc[-LOOKBACK:][feature_cols].to_numpy(dtype=np.float32)
    x = artifacts["scaler_x"].transform(window)[None, ...]
    tensor = torch.from_numpy(x.astype(np.float32))
    with torch.no_grad():
        pred = artifacts["model"](tensor).cpu().numpy()[0]
    pred = artifacts["scaler_y"].inverse_transform(pred.reshape(HORIZON, -1))

    center = daily[(daily["station"] == CENTER_STATION) & (pd.to_datetime(daily.index) <= today)]
    last_day = center.iloc[-1] if len(center) else daily[daily["station"] == CENTER_STATION].iloc[-1]
    start = today + pd.Timedelta(days=1)
    dates = pd.date_range(start, periods=HORIZON, freq="D")
    forecast = pd.DataFrame(pred, columns=target_cols, index=dates)
    forecast["pressure_drop"] = float(last_day.get("pressure_drop", 0.0) or 0.0)
    if "visibility" in daily.columns:
        center_vis = daily[daily["station"] == CENTER_STATION]["visibility"]
        forecast["visibility"] = float(center_vis.iloc[-1]) if len(center_vis) else 15000.0
    else:
        forecast["visibility"] = 15000.0
    if "sea_level_height_msl" in daily.columns:
        tide = daily[daily["station"] == CENTER_STATION]["sea_level_height_msl"]
        forecast["tide_anomaly"] = float((tide - tide.mean()).abs().iloc[-1]) if len(tide) else 0.1
    else:
        forecast["tide_anomaly"] = 0.1

    assessor = MarineRiskAssessor()
    risks = [assessor.evaluate(row) for _, row in forecast.iterrows()]
    forecast["risk_score"] = [r.amplified for r in risks]
    forecast["risk_level"] = [r.level for r in risks]
    forecast["advice"] = [r.advice for r in risks]

    payload = {
        "generated_at": pd.Timestamp.now(tz="Asia/Shanghai").isoformat(),
        "center": CENTER_STATION,
        "forecast": forecast.reset_index().rename(columns={"index": "date"}).to_dict(orient="records"),
        "latest_obs": last_day.to_dict(),
    }
    out = RESULT_DIR / "latest_forecast.json"
    serializable = json.loads(json.dumps(payload, default=_json_default))
    out.write_text(json.dumps(serializable, ensure_ascii=False, indent=2), encoding="utf-8")
    return serializable


def _json_default(obj):
    if isinstance(obj, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(obj).isoformat()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if pd.isna(obj):
        return None
    return str(obj)
