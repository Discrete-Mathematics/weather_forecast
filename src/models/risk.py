"""Four-level marine risk scoring with extreme-weather amplification."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import EXTREME_ALPHA, RISK_ANCHORS, RISK_LEVELS, RISK_WEIGHTS


@dataclass
class RiskResult:
    score: float
    amplified: float
    level: str
    advice: str
    components: dict


class MarineRiskAssessor:
    def __init__(
        self,
        weights: dict | None = None,
        anchors: dict | None = None,
        alpha: float = EXTREME_ALPHA,
    ) -> None:
        self.weights = weights or RISK_WEIGHTS
        self.anchors = anchors or RISK_ANCHORS
        self.alpha = alpha

    def _score_one(self, name: str, value: float) -> float:
        low, high = self.anchors[name]
        if pd.isna(value):
            return 0.0
        if high >= low:
            return float(np.clip((value - low) / (high - low + 1e-6), 0.0, 1.0))
        # Reversed indicator (e.g. visibility): larger raw value is safer.
        return float(np.clip((low - value) / (low - high + 1e-6), 0.0, 1.0))

    def evaluate(self, row: dict | pd.Series) -> RiskResult:
        data = dict(row)
        components = {}
        raw = 0.0
        for name, weight in self.weights.items():
            s = self._score_one(name, float(data.get(name, np.nan)))
            components[name] = s
            raw += weight * s

        extreme = (
            max(0.0, components.get("wave_height", 0.0) - 0.70)
            + max(0.0, components.get("wind_speed_10m", 0.0) - 0.70)
            + max(0.0, components.get("pressure_drop", 0.0) - 0.70)
        )
        amplified = float(np.clip(raw * (1.0 + self.alpha * extreme), 0.0, 1.0))
        level, advice = self._grade(amplified)
        return RiskResult(
            score=float(raw),
            amplified=amplified,
            level=level,
            advice=advice,
            components=components,
        )

    def evaluate_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        records = [self.evaluate(row).amplified for _, row in df.iterrows()]
        levels = [self.evaluate(row).level for _, row in df.iterrows()]
        out = df.copy()
        out["risk_score"] = records
        out["risk_level"] = levels
        return out

    @staticmethod
    def _grade(score: float) -> tuple[str, str]:
        for threshold, level, advice in RISK_LEVELS:
            if score < threshold:
                return level, advice
        return RISK_LEVELS[-1][1], RISK_LEVELS[-1][2]
