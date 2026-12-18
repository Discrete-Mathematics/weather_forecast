"""Project configuration: stations, APIs, model and risk settings."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
CHECKPOINT_DIR = ROOT / "checkpoints"
FIGURE_DIR = ROOT / "figures"
RESULT_DIR = ROOT / "results"

for _p in (DATA_DIR, CHECKPOINT_DIR, FIGURE_DIR, RESULT_DIR):
    _p.mkdir(parents=True, exist_ok=True)

# Dalian nearshore grid (Bohai / North Yellow Sea). Sea-preferring cells.
STATIONS = {
    "dalian_bay": {"name": "大连湾", "lat": 38.92, "lon": 121.65},
    "changhai": {"name": "长海外海", "lat": 39.27, "lon": 122.59},
    "lvshun": {"name": "旅顺近海", "lat": 38.80, "lon": 121.24},
    "jinzhou_bay": {"name": "金州湾", "lat": 39.10, "lon": 121.80},
    "bohai_strait": {"name": "渤海海峡", "lat": 38.60, "lon": 121.10},
}

CENTER_STATION = "dalian_bay"

# Historical window: three months ending a few days before today (ERA5 delay).
HIST_START = "2026-07-06"
HIST_END = "2026-10-06"
# Live forecast context. Open-Meteo forecast past_days max is 92.
PAST_DAYS = 90

TIMEZONE = "Asia/Shanghai"
RESAMPLE_RULE = "6h"

WEATHER_ARCHIVE = "https://archive-api.open-meteo.com/v1/archive"
WEATHER_FORECAST = "https://api.open-meteo.com/v1/forecast"
MARINE_API = "https://marine-api.open-meteo.com/v1/marine"
AIR_QUALITY_API = "https://air-quality-api.open-meteo.com/v1/air-quality"

WEATHER_HOURLY = [
    "temperature_2m",
    "relative_humidity_2m",
    "pressure_msl",
    "wind_speed_10m",
    "wind_direction_10m",
    "visibility",
    "precipitation",
    "cloud_cover",
]
MARINE_HOURLY = [
    "wave_height",
    "wave_direction",
    "wave_period",
    "sea_surface_temperature",
    "ocean_current_velocity",
    "ocean_current_direction",
    "sea_level_height_msl",
]
AIR_HOURLY = ["uv_index", "pm2_5"]

LOOKBACK = 21  # 21 x 6h = 5.25 days of encoder context (also used at daily scale)
HORIZON = 7  # 7-day forecast after daily aggregation
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.2
BATCH_SIZE = 32
EPOCHS = 40
LEARNING_RATE = 1e-3
SEED = 42

TARGETS = [
    "wave_height",
    "wind_speed_10m",
    "sea_surface_temperature",
    "ocean_current_velocity",
    "pressure_msl",
    "temperature_2m",
]

TARGET_LABELS = {
    "wave_height": "海浪高度 (m)",
    "wind_speed_10m": "风速 (m/s)",
    "sea_surface_temperature": "海表温度 (°C)",
    "ocean_current_velocity": "海流速度 (km/h)",
    "pressure_msl": "海平面气压 (hPa)",
    "temperature_2m": "气温 (°C)",
}

# Risk indicator weights (sum to 1).
RISK_WEIGHTS = {
    "wave_height": 0.28,
    "wind_speed_10m": 0.22,
    "pressure_drop": 0.15,
    "ocean_current_velocity": 0.12,
    "visibility": 0.13,
    "tide_anomaly": 0.10,
}

# Piecewise linear score anchors: (safe_low, danger_high) in physical units.
RISK_ANCHORS = {
    "wave_height": (0.5, 3.5),
    "wind_speed_10m": (4.0, 20.0),
    "pressure_drop": (0.5, 8.0),
    "ocean_current_velocity": (0.4, 3.5),
    "visibility": (20000.0, 1000.0),  # higher visibility is safer; reversed
    "tide_anomaly": (0.05, 0.60),
}

RISK_LEVELS = [
    (0.25, "安全", "适合出海作业"),
    (0.50, "注意", "加强值守，关注海况变化"),
    (0.75, "危险", "建议避风避浪，限制作业"),
    (1.01, "禁止出海", "停止海上作业与航行"),
]

EXTREME_ALPHA = 0.65
CACHE_TTL_SECONDS = 30 * 60

NULLSCHOOL_BASE = (
    "https://earth.nullschool.net/"
    "?push_animated=1&show_loading=0&webview_progress_bar=1&theme=light"
)
