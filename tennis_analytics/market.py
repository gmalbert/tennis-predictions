"""Market comparison, CLV tracking, staking gates, and value filters."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


def devig_two_way(odds_a: float, odds_b: float) -> tuple[float, float]:
    """Remove a two-way market's overround by proportional normalization."""
    a, b = float(odds_a), float(odds_b)
    if a <= 1.0 or b <= 1.0:
        raise ValueError("decimal odds must be greater than 1")
    raw_a, raw_b = 1.0 / a, 1.0 / b
    total = raw_a + raw_b
    return raw_a / total, raw_b / total


def expected_value(model_probability: float, decimal_odds: float) -> float:
    return float(model_probability) * float(decimal_odds) - 1.0


def find_value_bets(
    matches: pd.DataFrame,
    min_edge: float = 0.03,
    *,
    model_col: str = "model_probability",
    odds_col: str = "decimal_odds",
    opponent_odds_col: str | None = "opponent_decimal_odds",
) -> pd.DataFrame:
    """Filter selections where model probability beats de-vigged market by edge."""
    out = matches.copy()
    if out.empty:
        return out.assign(market_probability=pd.Series(dtype=float), edge=pd.Series(dtype=float))
    model = pd.to_numeric(out[model_col], errors="coerce")
    odds = pd.to_numeric(out[odds_col], errors="coerce")
    if opponent_odds_col and opponent_odds_col in out:
        opponent = pd.to_numeric(out[opponent_odds_col], errors="coerce")
        raw = 1.0 / odds
        out["market_probability"] = raw / (raw + 1.0 / opponent)
    else:
        out["market_probability"] = 1.0 / odds
    out["edge"] = model - out["market_probability"]
    out["expected_value"] = model * odds - 1.0
    out["is_value"] = out["edge"] >= float(min_edge)
    return out[out["is_value"]].sort_values(["edge", "expected_value"], ascending=False)


def flag_surface_arbitrage(
    selections: pd.DataFrame,
    min_surface_delta: float = 0.08,
    min_market_gap: float = 0.03,
) -> pd.DataFrame:
    """Highlight prices that ignore a player's surface-specific advantage."""
    out = selections.copy()
    required = {"surface_win_rate", "overall_win_rate", "model_probability", "market_probability"}
    missing = required - set(out.columns)
    if missing:
        raise ValueError(f"surface arbitrage missing columns: {sorted(missing)}")
    out["surface_delta"] = out["surface_win_rate"] - out["overall_win_rate"]
    out["market_gap"] = out["model_probability"] - out["market_probability"]
    out["surface_arbitrage"] = (
        (out["surface_delta"] >= min_surface_delta)
        & (out["market_gap"] >= min_market_gap)
    )
    return out[out["surface_arbitrage"]].sort_values("market_gap", ascending=False)


def closing_line_value(selection_odds: float, closing_odds: float) -> float:
    """CLV as relative improvement in implied probability (positive is good)."""
    selection, closing = float(selection_odds), float(closing_odds)
    if selection <= 1.0 or closing <= 1.0:
        raise ValueError("decimal odds must be greater than 1")
    return selection / closing - 1.0


def flat_or_fractional_kelly(
    probability: float,
    odds: float,
    *,
    calibration_passed: bool = False,
    clv_bets: int = 0,
    positive_clv: bool = False,
    fraction: float = 0.25,
    flat_stake: float = 1.0,
) -> dict[str, float | str]:
    """Enforce flat research stakes until calibration and CLV evidence exist."""
    if not (calibration_passed and positive_clv and clv_bets >= 500):
        return {"method": "flat_research", "stake_units": float(flat_stake)}
    p, decimal = float(probability), float(odds)
    q, b = 1.0 - p, decimal - 1.0
    full_kelly = max(0.0, (b * p - q) / b) if b > 0 else 0.0
    return {
        "method": f"{fraction:g}_kelly",
        "stake_units": float(full_kelly * fraction),
        "full_kelly_fraction": float(full_kelly),
    }


def correlated_parlay_probability(
    leg_probabilities: Iterable[float],
    pairwise_correlation: float = 0.0,
) -> float:
    """Conservative shared-player/tournament adjustment for research parlays."""
    probs = np.asarray(list(leg_probabilities), dtype=float)
    if probs.size == 0 or np.any((probs < 0) | (probs > 1)):
        raise ValueError("leg probabilities must be a non-empty sequence in [0, 1]")
    independent = float(np.prod(probs))
    rho = float(np.clip(pairwise_correlation, -0.5, 0.95))
    # Positive shared risk reduces the naive joint probability; negative
    # correlation receives a smaller upside adjustment to stay conservative.
    penalty = rho * float(np.sum(probs * (1.0 - probs))) / max(probs.size, 1)
    return float(np.clip(independent * (1.0 - max(penalty, -0.25)), 0.0, 1.0))


class BetTracker:
    """Append-only paper bet ledger with closing-line and ROI summaries."""

    COLUMNS = [
        "bet_id", "match_id", "selection", "market", "tour", "surface",
        "placed_at", "selection_odds", "model_probability", "stake",
        "closing_odds", "result", "profit", "clv", "model_version",
    ]

    def __init__(self, path: str | Path | None = None):
        self.path = Path(path) if path is not None else None
        if self.path is not None and self.path.exists():
            self._data = pd.read_csv(self.path)
        else:
            self._data = pd.DataFrame(columns=self.COLUMNS)

    def _save(self) -> None:
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._data.to_csv(self.path, index=False)

    def record_pick(
        self,
        match_id: str,
        selection: str,
        selection_odds: float,
        model_probability: float,
        *,
        market: str = "match_winner",
        tour: str = "unknown",
        surface: str = "unknown",
        stake: float = 1.0,
        model_version: str = "unknown",
        placed_at: str | None = None,
    ) -> str:
        if float(selection_odds) <= 1.0:
            raise ValueError("selection_odds must be greater than 1")
        if not 0.0 <= float(model_probability) <= 1.0:
            raise ValueError("model_probability must be between 0 and 1")
        timestamp = placed_at or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")
        bet_id = f"{match_id}:{market}:{len(self._data) + 1}"
        row = {
            "bet_id": bet_id,
            "match_id": match_id,
            "selection": selection,
            "market": market,
            "tour": tour,
            "surface": surface,
            "placed_at": timestamp,
            "selection_odds": float(selection_odds),
            "model_probability": float(model_probability),
            "stake": float(stake),
            "closing_odds": np.nan,
            "result": "pending",
            "profit": np.nan,
            "clv": np.nan,
            "model_version": model_version,
        }
        if self._data.empty:
            self._data = pd.DataFrame([row], columns=self.COLUMNS)
        else:
            self._data = pd.concat([self._data, pd.DataFrame([row])], ignore_index=True)
        self._save()
        return bet_id

    def settle(
        self,
        bet_id: str,
        result: str,
        *,
        closing_odds: float | None = None,
    ) -> None:
        if result not in {"win", "loss", "push", "void"}:
            raise ValueError("result must be win, loss, push, or void")
        mask = self._data["bet_id"] == bet_id
        if mask.sum() != 1:
            raise KeyError(f"unknown or duplicate bet_id: {bet_id}")
        idx = self._data.index[mask][0]
        stake = float(self._data.at[idx, "stake"])
        odds = float(self._data.at[idx, "selection_odds"])
        profit = stake * (odds - 1.0) if result == "win" else -stake if result == "loss" else 0.0
        self._data.at[idx, "result"] = result
        self._data.at[idx, "profit"] = profit
        if closing_odds is not None:
            self._data.at[idx, "closing_odds"] = float(closing_odds)
            self._data.at[idx, "clv"] = closing_line_value(odds, float(closing_odds))
        self._save()

    def frame(self) -> pd.DataFrame:
        return self._data.copy()

    def summary(self) -> dict[str, Any]:
        settled = self._data[self._data["result"].isin(["win", "loss", "push", "void"])].copy()
        risked = pd.to_numeric(settled["stake"], errors="coerce").sum()
        profit = pd.to_numeric(settled["profit"], errors="coerce").sum()
        clv = pd.to_numeric(settled["clv"], errors="coerce").dropna()
        return {
            "bets": int(len(self._data)),
            "settled": int(len(settled)),
            "profit": float(profit),
            "roi": float(profit / risked) if risked else np.nan,
            "mean_clv": float(clv.mean()) if len(clv) else np.nan,
            "positive_clv_rate": float((clv > 0).mean()) if len(clv) else np.nan,
        }
