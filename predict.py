"""
predict.py
----------
MatchPredictor and TournamentSimulator for live inference.

The trained model is loaded from data_files/tennis_predictor.pkl.
Player ELO / form are resolved via name lookup in the features parquet.

Usage:
    from predict import load_model, MatchPredictor, TournamentSimulator
    
    data = load_model()
    predictor = MatchPredictor.from_model_dict(data, features_df)
    winner, prob = predictor.predict_by_name("Carlos Alcaraz", "Jannik Sinner", "Clay")
"""

import os
import pickle
from typing import Any

import numpy as np
import pandas as pd

MODEL_PATH = os.path.join("data_files", "tennis_predictor.pkl")


# ── Section 3 — load helper ───────────────────────────────────────────────────

def load_model(path: str = MODEL_PATH) -> dict:
    """Load the pickled model dict produced by train.py."""
    with open(path, "rb") as f:
        return pickle.load(f)


# ── Section 4 — MatchPredictor ────────────────────────────────────────────────

class MatchPredictor:
    """
    Use a trained model + features parquet to predict match outcomes.

    ELO, form, and H2H are resolved by player *name* lookup in the parquet,
    so callers don't need to track internal player IDs.
    """

    def __init__(self, model: Any, feature_names: list[str], features_df: pd.DataFrame):
        self.model         = model
        self.feature_names = feature_names
        self._df           = features_df  # full features parquet

    # ------------------------------------------------------------------
    @classmethod
    def from_model_dict(cls, model_dict: dict, features_df: pd.DataFrame) -> "MatchPredictor":
        return cls(model_dict["model"], model_dict["feature_names"], features_df)

    # ------------------------------------------------------------------
    def _latest_elo(self, name: str) -> float:
        """Most recent overall pre-match ELO for a player (by name)."""
        df = self._df
        mask = (df["winner_name"] == name) | (df["loser_name"] == name)
        sub  = df[mask]
        if sub.empty:
            return 1500.0
        row = sub.iloc[-1]
        return float(row["elo_pre_w"] if row["winner_name"] == name else row["elo_pre_l"])

    def _latest_surface_elo(self, name: str, surface: str) -> float:
        """Most recent surface-specific pre-match ELO for a player."""
        df   = self._df
        surf = surface.capitalize()
        mask = (
            ((df["winner_name"] == name) | (df["loser_name"] == name))
            & (df["surface"].str.capitalize() == surf)
        )
        sub = df[mask]
        if sub.empty:
            return 1500.0
        row = sub.iloc[-1]
        return float(row["elo_surf_pre_w"] if row["winner_name"] == name else row["elo_surf_pre_l"])

    def _h2h(self, p1: str, p2: str) -> tuple[int, int]:
        """Historical H2H wins (p1 vs p2, p2 vs p1) from the parquet."""
        df   = self._df
        mask = (
            ((df["winner_name"] == p1) & (df["loser_name"] == p2))
            | ((df["winner_name"] == p2) & (df["loser_name"] == p1))
        )
        sub = df[mask]
        if sub.empty:
            return 0, 0
        p1_wins = int((sub["winner_name"] == p1).sum())
        p2_wins = int((sub["winner_name"] == p2).sum())
        return p1_wins, p2_wins

    def _recent_form(self, name: str, window: int = 20) -> float:
        """Win rate over the last `window` matches from the parquet."""
        df   = self._df
        mask = (df["winner_name"] == name) | (df["loser_name"] == name)
        sub  = df[mask].tail(window)
        if sub.empty:
            return 0.5
        wins = float((sub["winner_name"] == name).sum())
        return wins / len(sub)

    def _latest_player_value(self, name: str, winner_col: str, loser_col: str, default: float) -> float:
        df = self._df
        sub = df[(df["winner_name"] == name) | (df["loser_name"] == name)]
        if sub.empty:
            return float(default)
        row = sub.iloc[-1]
        value = row.get(winner_col if row["winner_name"] == name else loser_col, default)
        return float(value) if pd.notna(value) else float(default)

    def _latest_surface_player_value(
        self, name: str, surface: str, winner_col: str, loser_col: str, default: float,
    ) -> float:
        """Latest pre-match value for a player on the requested surface."""
        surface_rows = self._df[
            ((self._df["winner_name"] == name) | (self._df["loser_name"] == name))
            & (self._df["surface"].astype(str).str.casefold() == surface.casefold())
        ]
        if surface_rows.empty:
            return float(default)
        row = surface_rows.iloc[-1]
        value = row.get(winner_col if row["winner_name"] == name else loser_col, default)
        return float(value) if pd.notna(value) else float(default)

    def _surface_h2h(self, p1: str, p2: str, surface: str) -> tuple[int, int, int, int]:
        df = self._df
        pair = df[
            ((df["winner_name"] == p1) & (df["loser_name"] == p2))
            | ((df["winner_name"] == p2) & (df["loser_name"] == p1))
        ].sort_values("tourney_date")
        surface_rows = pair[pair["surface"].astype(str).str.casefold() == surface.casefold()]
        last3 = pair.tail(3)
        return (
            int((surface_rows["winner_name"] == p1).sum()),
            int((surface_rows["winner_name"] == p2).sum()),
            int((last3["winner_name"] == p1).sum()),
            int((last3["winner_name"] == p2).sum()),
        )

    # ------------------------------------------------------------------
    def build_feature_vector(
        self,
        p1: str,
        p2: str,
        surface: str,
        rank1: int | None = None,
        rank2: int | None = None,
        height1: float | None = None,
        height2: float | None = None,
        age1: float | None = None,
        age2: float | None = None,
        market_prob_p1: float | None = None,
        round_name: str = "R32",
        best_of: int = 3,
        hand1: str | None = None,
        hand2: str | None = None,
        travel_km1: float = 0.0,
        travel_km2: float = 0.0,
        timezone_shift1: float = 0.0,
        timezone_shift2: float = 0.0,
        qualifier1: bool = False,
        qualifier2: bool = False,
        surface_speed: float | None = None,
    ) -> np.ndarray:
        """
        Build the FEATURE_COLS vector for a future match.
        rank, height, age default to 0 (neutral difference) when unknown.
        market_prob_p1: devigged implied probability for p1 from live odds
            (e.g. from Flashscore or Matchstat).  Pass None to use neutral (0.0).
        """
        elo1   = self._latest_elo(p1)
        elo2   = self._latest_elo(p2)
        surf1  = self._latest_surface_elo(p1, surface)
        surf2  = self._latest_surface_elo(p2, surface)
        h2h1, h2h2 = self._h2h(p1, p2)
        sh1, sh2, last1, last2 = self._surface_h2h(p1, p2, surface)
        f1     = self._recent_form(p1)
        f2     = self._recent_form(p2)

        serve1 = self._latest_player_value(p1, "serve_point_prob_w", "serve_point_prob_l", 0.62)
        serve2 = self._latest_player_value(p2, "serve_point_prob_w", "serve_point_prob_l", 0.62)
        return1 = self._latest_player_value(p1, "return_win_pct_w", "return_win_pct_l", 38.0)
        return2 = self._latest_player_value(p2, "return_win_pct_w", "return_win_pct_l", 38.0)
        surface_serve1 = self._latest_surface_player_value(
            p1, surface, "surface_serve_strength_w", "surface_serve_strength_l", 0.62,
        )
        surface_serve2 = self._latest_surface_player_value(
            p2, surface, "surface_serve_strength_w", "surface_serve_strength_l", 0.62,
        )
        surface_return1 = self._latest_surface_player_value(
            p1, surface, "surface_return_strength_w", "surface_return_strength_l", 0.38,
        )
        surface_return2 = self._latest_surface_player_value(
            p2, surface, "surface_return_strength_w", "surface_return_strength_l", 0.38,
        )
        surface_reliability1 = self._latest_surface_player_value(
            p1, surface, "surface_strength_reliability_w", "surface_strength_reliability_l", 0.0,
        )
        surface_reliability2 = self._latest_surface_player_value(
            p2, surface, "surface_strength_reliability_w", "surface_strength_reliability_l", 0.0,
        )
        tb1 = self._latest_player_value(p1, "tiebreak_win_pct_w", "tiebreak_win_pct_l", 50.0)
        tb2 = self._latest_player_value(p2, "tiebreak_win_pct_w", "tiebreak_win_pct_l", 50.0)
        momentum1 = self._latest_player_value(p1, "momentum_w", "momentum_l", 50.0)
        momentum2 = self._latest_player_value(p2, "momentum_w", "momentum_l", 50.0)
        rank_change1 = self._latest_player_value(p1, "rank_change_52w_w", "rank_change_52w_l", 0.0)
        rank_change2 = self._latest_player_value(p2, "rank_change_52w_w", "rank_change_52w_l", 0.0)
        consecutive1 = self._latest_player_value(p1, "days_consecutive_w", "days_consecutive_l", 0.0)
        consecutive2 = self._latest_player_value(p2, "days_consecutive_w", "days_consecutive_l", 0.0)
        minutes1 = self._latest_player_value(p1, "minutes_7d_w", "minutes_7d_l", 0.0)
        minutes2 = self._latest_player_value(p2, "minutes_7d_w", "minutes_7d_l", 0.0)
        depth1 = self._latest_player_value(p1, "previous_week_depth_w", "previous_week_depth_l", 0.0)
        depth2 = self._latest_player_value(p2, "previous_week_depth_w", "previous_week_depth_l", 0.0)

        r1 = rank1 or 500
        r2 = rank2 or 500
        ht1 = height1 or 183.0
        ht2 = height2 or 183.0
        a1  = age1 or 25.0
        a2  = age2 or 25.0
        surface_key = surface.strip().capitalize()
        surface_code = {"Hard": 0, "Clay": 1, "Grass": 2, "Carpet": 3, "Indoor Hard": 3}.get(surface_key, 0)
        speed = surface_speed if surface_speed is not None else {
            "Grass": 85.0, "Hard": 60.0, "Indoor Hard": 78.0, "Carpet": 78.0, "Clay": 30.0,
        }.get(surface_key, 55.0)
        round_number = {"R128": 1, "R64": 2, "R32": 3, "R16": 4, "QF": 5, "SF": 6, "F": 7}.get(round_name, 3)
        hand1 = (hand1 or "U").upper()
        hand2 = (hand2 or "U").upper()
        hand_matchup = 1.0 if hand1 == "L" and hand2 == "R" else -1.0 if hand1 == "R" and hand2 == "L" else 0.0
        fatigue_diff = (consecutive2 - consecutive1) * 0.5 + (minutes2 - minutes1) / 300.0
        ranking_mismatch = float(((r2 - r1) * ((elo1 + surf1) - (elo2 + surf2)) < 0) or (abs(r2-r1) > 50 and abs((elo1+surf1)-(elo2+surf2)) < 50))

        vec = {
            "elo_diff":         elo1 - elo2,
            "surface_elo_diff": surf1 - surf2,
            "total_elo_diff":   (elo1 + surf1) - (elo2 + surf2),
            "h2h_diff":         h2h1 - h2h2,
            "form_diff":        f1 - f2,
            "rank_diff":        r2 - r1,        # positive = p1 ranked higher
            "height_diff":      ht1 - ht2,
            "age_diff":         a1 - a2,
            "serve_point_diff": serve1 - serve2,
            "return_win_diff": return1 - return2,
            "surface_serve_strength_diff": surface_serve1 - surface_serve2,
            "surface_return_strength_diff": surface_return1 - surface_return2,
            "surface_strength_reliability_diff": surface_reliability1 - surface_reliability2,
            "tiebreak_win_diff": tb1 - tb2,
            "h2h_surface_diff": sh1 - sh2,
            "h2h_last3_diff": last1 - last2,
            "days_consecutive_diff": consecutive2 - consecutive1,
            "round_number": float(round_number),
            "rank_change_52w_diff": rank_change1 - rank_change2,
            "momentum_diff": momentum1 - momentum2,
            "fatigue_diff": fatigue_diff,
            "travel_km_diff": float(travel_km2) - float(travel_km1),
            "timezone_shift_diff": float(timezone_shift2) - float(timezone_shift1),
            "minutes_7d_diff": minutes2 - minutes1,
            "previous_week_depth_diff": depth2 - depth1,
            "qualifier_diff": float(qualifier2) - float(qualifier1),
            "ranking_mismatch": ranking_mismatch,
            "surface_speed": float(speed),
            "handedness_matchup": hand_matchup,
            "surface_enc": float(surface_code),
            "best_of": float(best_of),
            # 2*p1_mkt_prob - 1 → signed diff; 0.0 = neutral (no odds available)
            "mkt_prob_diff":    (2.0 * market_prob_p1 - 1.0) if market_prob_p1 is not None else 0.0,
        }
        return np.array([vec[f] for f in self.feature_names if f in vec], dtype=float).reshape(1, -1)

    # ------------------------------------------------------------------
    def predict(
        self,
        p1: str,
        p2: str,
        surface: str,
        **kwargs,
    ) -> tuple[str, float]:
        """
        Predict winner and P1's win probability.
        Returns (predicted_winner_name, p1_win_probability).
        """
        X = self.build_feature_vector(p1, p2, surface, **kwargs)
        if hasattr(self.model, "predict_proba"):
            proba = self.model.predict_proba(X)[0]
            # label 1 = p1 wins (positive diff = p1 better)
            p1_prob = float(proba[1])
        else:
            pred = int(self.model.predict(X)[0])
            p1_prob = 1.0 if pred == 1 else 0.0

        # Confidence discount when rankings and xElo conflict. This keeps the
        # direction but shrinks an uncertain probability toward 50%.
        vector = X
        if "ranking_mismatch" in self.feature_names:
            mismatch = vector[0, self.feature_names.index("ranking_mismatch")]
            if mismatch >= 0.5:
                p1_prob = 0.5 + (p1_prob - 0.5) * 0.8
        winner = p1 if p1_prob >= 0.5 else p2
        return winner, p1_prob

    def predict_prob(self, p1: str, p2: str, surface: str, **kwargs) -> float:
        """Convenience: just return P1 win probability (0–1)."""
        _, p1_prob = self.predict(p1, p2, surface, **kwargs)
        return p1_prob

    def prediction_details(self, p1: str, p2: str, surface: str, **kwargs) -> dict:
        """Winner, completion-adjusted probability, and exact scoring markets."""
        from tennis_analytics.analytics import conditional_unconditional_probability
        from tennis_analytics.scoring import TennisRules, match_distribution

        winner, probability = self.predict(p1, p2, surface, **kwargs)
        serve1 = self._latest_player_value(p1, "serve_point_prob_w", "serve_point_prob_l", 0.62)
        serve2 = self._latest_player_value(p2, "serve_point_prob_w", "serve_point_prob_l", 0.62)
        best_of = int(kwargs.get("best_of", 3))
        scoring = match_distribution(serve1, serve2, TennisRules(best_of=best_of))
        risks = conditional_unconditional_probability(
            probability,
            float(kwargs.get("retirement_risk1", 0.01)),
            float(kwargs.get("retirement_risk2", 0.01)),
        )
        return {"winner": winner, "model_probability_p1": probability, **risks, **scoring}


# ── Section 6 — TournamentSimulator ───────────────────────────────────────────

class TournamentSimulator:
    """Simulate a single-elimination bracket."""

    def __init__(self, predictor: MatchPredictor):
        self.predictor = predictor

    ROUND_NAMES = ["R1", "R2", "R3", "QF", "SF", "Final"]

    def simulate(
        self, draw: list[tuple[str, str]], surface: str
    ) -> tuple[list[dict], tuple[str, str]]:
        """
        Simulate a single-elimination bracket.

        Parameters
        ----------
        draw : list of (player_id_or_name, display_name) tuples, in seeded order.
               Length must be a power of 2.
        surface : court surface for all matches.

        Returns
        -------
        results  : list of dicts with keys round, match, winner, confidence
        champion : (id_or_name, display_name) tuple
        """
        current    = list(draw)
        results    = []
        round_num  = 0

        while len(current) > 1:
            rnd       = self.ROUND_NAMES[min(round_num, len(self.ROUND_NAMES) - 1)]
            next_round: list[tuple[str, str]] = []

            for i in range(0, len(current), 2):
                p1_id, p1_name = current[i]
                p2_id, p2_name = current[i + 1]
                winner_name, conf = self.predictor.predict(p1_name, p2_name, surface)
                winner_id   = p1_id if winner_name == p1_name else p2_id
                next_round.append((winner_id, winner_name))
                results.append({
                    "round":      rnd,
                    "match":      f"{p1_name} vs {p2_name}",
                    "winner":     winner_name,
                    "confidence": f"{max(conf, 1 - conf):.1%}",
                })

            current   = next_round
            round_num += 1

        champion = current[0]
        return results, champion

    def print_bracket(self, results: list[dict], champion: tuple[str, str]) -> None:
        """Pretty-print simulated bracket results."""
        print("\n" + "=" * 60)
        print("BRACKET SIMULATION RESULTS")
        print("=" * 60)
        current_round = None
        for r in results:
            if r["round"] != current_round:
                current_round = r["round"]
                print(f"\n  [{current_round}]")
            print(f"    {r['match'][:45]:45s}  → {r['winner']}  ({r['confidence']})")
        print(f"\n🏆 Champion: {champion[1]}")
        print("=" * 60)


# ── Quick sanity check when run directly ──────────────────────────────────────

if __name__ == "__main__":
    import sys

    if not os.path.exists(MODEL_PATH):
        print(f"Model not found at {MODEL_PATH} — run `python train.py` first.")
        sys.exit(1)

    parquet = os.path.join("data_files", "features_2020_present.parquet")
    print(f"Loading model from {MODEL_PATH} …")
    data = load_model()
    print(f"  Model: {data['model_name']}  accuracy: {data['accuracy']:.2%}")
    print(f"  Features: {data['feature_names']}")

    print(f"\nLoading features from {parquet} …")
    df = pd.read_parquet(parquet)

    predictor = MatchPredictor.from_model_dict(data, df)

    # Sample prediction — two top-10 players
    test_matches = [
        ("Jannik Sinner",    "Carlos Alcaraz", "Hard"),
        ("Novak Djokovic",   "Rafael Nadal",   "Clay"),
        ("Carlos Alcaraz",   "Jannik Sinner",  "Clay"),
    ]
    print("\nSample predictions:")
    print(f"  {'Match':45s}  {'P1 prob':>8s}  {'Predicted winner'}")
    print("  " + "-" * 75)
    for p1, p2, surf in test_matches:
        winner, prob = predictor.predict(p1, p2, surf)
        elo1 = predictor._latest_elo(p1)
        elo2 = predictor._latest_elo(p2)
        print(
            f"  {p1} vs {p2} ({surf}):{'':5s}"
            f"  {prob:>7.1%}    {winner}"
            f"   [ELO {elo1:.0f} vs {elo2:.0f}]"
        )
