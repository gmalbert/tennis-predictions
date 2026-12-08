"""Leakage-aware validation, calibration, market baselines, and release gates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


def probability_metrics(y_true: Iterable[int], probability: Iterable[float]) -> dict[str, float]:
    y = np.asarray(list(y_true), dtype=int)
    p = np.clip(np.asarray(list(probability), dtype=float), 1e-7, 1.0 - 1e-7)
    if len(y) != len(p) or len(y) == 0:
        raise ValueError("y_true and probability must have the same non-zero length")
    metrics = {
        "accuracy": float(np.mean((p >= 0.5).astype(int) == y)),
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
    }
    metrics["auc"] = float(roc_auc_score(y, p)) if len(np.unique(y)) > 1 else np.nan
    return metrics


def calibration_table(
    y_true: Iterable[int],
    probability: Iterable[float],
    bins: int = 10,
) -> pd.DataFrame:
    y = np.asarray(list(y_true), dtype=int)
    p = np.asarray(list(probability), dtype=float)
    bucket = pd.cut(p, np.linspace(0.0, 1.0, bins + 1), include_lowest=True)
    return (
        pd.DataFrame({"target": y, "probability": p, "bucket": bucket})
        .groupby("bucket", observed=False)
        .agg(forecasts=("target", "size"), actual_rate=("target", "mean"), mean_probability=("probability", "mean"))
        .reset_index()
    )


def segmented_report(
    frame: pd.DataFrame,
    target_col: str = "target",
    probability_col: str = "model_probability",
    segment_cols: Iterable[str] = (
        "tour", "surface", "round", "tournament_level", "format",
        "ranking_depth", "qualifier_status", "favorite_status", "odds_bucket",
    ),
) -> pd.DataFrame:
    rows = []
    for segment in segment_cols:
        if segment not in frame:
            continue
        for value, group in frame.groupby(segment, dropna=False):
            if group.empty:
                continue
            metrics = probability_metrics(group[target_col], group[probability_col])
            rows.append({"segment": segment, "value": value, "forecasts": len(group), **metrics})
    return pd.DataFrame(rows)


def market_comparison_report(
    frame: pd.DataFrame,
    target_col: str = "target",
    model_col: str = "model_probability",
    market_col: str = "market_probability",
) -> dict[str, dict[str, float]]:
    valid = frame.dropna(subset=[target_col, model_col, market_col])
    if valid.empty:
        return {}
    model = probability_metrics(valid[target_col], valid[model_col])
    market = probability_metrics(valid[target_col], valid[market_col])
    return {
        "model": model,
        "market": market,
        "improvement": {
            "brier": market["brier"] - model["brier"],
            "log_loss": market["log_loss"] - model["log_loss"],
        },
    }


class IsotonicProbabilityCalibrator:
    """Later-slice isotonic calibration with a constant small-sample fallback."""

    def __init__(self):
        self.model: IsotonicRegression | None = None
        self.constant: float | None = None

    def fit(self, probability: Iterable[float], y_true: Iterable[int]) -> "IsotonicProbabilityCalibrator":
        p = np.asarray(list(probability), dtype=float)
        y = np.asarray(list(y_true), dtype=int)
        if len(p) != len(y) or len(p) == 0:
            raise ValueError("calibration arrays must have the same non-zero length")
        if len(np.unique(p)) < 2 or len(np.unique(y)) < 2:
            self.constant = float(y.mean())
            self.model = None
        else:
            self.model = IsotonicRegression(out_of_bounds="clip").fit(p, y)
            self.constant = None
        return self

    def transform(self, probability: Iterable[float]) -> np.ndarray:
        p = np.asarray(list(probability), dtype=float)
        if self.model is not None:
            return np.clip(self.model.predict(p), 0.0, 1.0)
        if self.constant is not None:
            return np.full_like(p, self.constant, dtype=float)
        raise RuntimeError("calibrator is not fitted")


@dataclass(frozen=True)
class ExpandingTournamentFold:
    train_index: np.ndarray
    calibration_index: np.ndarray
    test_index: np.ndarray
    test_tournament: str


def expanding_tournament_splits(
    frame: pd.DataFrame,
    date_col: str = "tourney_date",
    tournament_col: str = "tourney_id",
    min_train_tournaments: int = 20,
    gap_tournaments: int = 1,
    calibration_tournaments: int = 3,
) -> list[ExpandingTournamentFold]:
    """Tournament-forward folds with a gap and later calibration slice."""
    data = frame.copy()
    data[date_col] = pd.to_datetime(data[date_col])
    order = (
        data.groupby(tournament_col)[date_col]
        .min()
        .sort_values()
        .index.astype(str)
        .tolist()
    )
    tournament_strings = data[tournament_col].astype(str)
    folds = []
    start = min_train_tournaments + gap_tournaments + calibration_tournaments
    for test_pos in range(start, len(order)):
        train_end = test_pos - gap_tournaments - calibration_tournaments
        calibration_end = test_pos - gap_tournaments
        train_tournaments = order[:train_end]
        calibration = order[train_end:calibration_end]
        test = order[test_pos]
        folds.append(
            ExpandingTournamentFold(
                train_index=data.index[tournament_strings.isin(train_tournaments)].to_numpy(),
                calibration_index=data.index[tournament_strings.isin(calibration)].to_numpy(),
                test_index=data.index[tournament_strings == test].to_numpy(),
                test_tournament=test,
            )
        )
    return folds


def player_leakage_audit(
    frame: pd.DataFrame,
    train_index: Iterable[int],
    test_index: Iterable[int],
    player_cols: tuple[str, str] = ("player_a_id", "player_b_id"),
) -> dict[str, float | int]:
    train = frame.loc[list(train_index)]
    test = frame.loc[list(test_index)]
    train_players = set(train[player_cols[0]].dropna()).union(train[player_cols[1]].dropna())
    test_players = set(test[player_cols[0]].dropna()).union(test[player_cols[1]].dropna())
    cold = test_players - train_players
    return {
        "train_players": len(train_players),
        "test_players": len(test_players),
        "cold_start_players": len(cold),
        "cold_start_rate": len(cold) / len(test_players) if test_players else 0.0,
    }


def retirement_hazard_calibration(
    observed_retirement: Iterable[int],
    predicted_risk: Iterable[float],
    bins: int = 5,
) -> pd.DataFrame:
    return calibration_table(observed_retirement, predicted_risk, bins=bins)


def live_latency_audit(observations: pd.DataFrame) -> dict[str, float | int]:
    """Measure set-end event to model-publication latency for live betting gates."""
    required = {"event_observed_at", "prediction_published_at"}
    missing = required - set(observations.columns)
    if missing:
        raise ValueError(f"latency audit missing: {sorted(missing)}")
    event = pd.to_datetime(observations["event_observed_at"], utc=True, errors="coerce")
    published = pd.to_datetime(observations["prediction_published_at"], utc=True, errors="coerce")
    latency = (published - event).dt.total_seconds().dropna()
    if latency.empty:
        return {"observations": 0, "median_seconds": np.nan, "p95_seconds": np.nan, "max_seconds": np.nan}
    return {
        "observations": int(len(latency)),
        "median_seconds": float(latency.median()),
        "p95_seconds": float(latency.quantile(.95)),
        "max_seconds": float(latency.max()),
    }


def release_gate(
    *,
    timestamped_forecasts: int,
    liquid_market_bets: int,
    mean_clv: float | None,
    model_log_loss: float | None,
    market_log_loss: float | None,
    stable_segments: bool,
) -> dict[str, object]:
    checks = {
        "forecast_volume": int(timestamped_forecasts) >= 2_000,
        "market_relative_log_loss": (
            model_log_loss is not None
            and market_log_loss is not None
            and float(model_log_loss) < float(market_log_loss)
        ),
        "clv_sample": int(liquid_market_bets) >= 500,
        "positive_clv": mean_clv is not None and float(mean_clv) > 0.0,
        "segment_stability": bool(stable_segments),
    }
    return {
        "passed": all(checks.values()),
        "checks": checks,
        "mode": "release" if all(checks.values()) else "paper_only",
    }
