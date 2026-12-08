import pandas as pd
import numpy as np

from features import _surface_adjusted_serve_strength
from predict import MatchPredictor


def _match(winner, loser, winner_points, loser_points, winner_opponent_elo, loser_opponent_elo):
    """A minimal completed match with valid aggregate serve-point fields."""
    return {
        "winner_id": winner,
        "loser_id": loser,
        "surface": "Hard",
        "w_svpt": 100,
        "w_1stWon": winner_points,
        "w_2ndWon": 0,
        "l_svpt": 100,
        "l_1stWon": loser_points,
        "l_2ndWon": 0,
        "elo_surf_pre_w": loser_opponent_elo,
        "elo_surf_pre_l": winner_opponent_elo,
    }


def test_surface_strength_is_pre_match_and_opponent_weighted():
    # The first match has no history, establishing the cold-start prior. A and
    # B then post the same 70% serve performance, but A does it against a much
    # stronger opponent. Before their later matchup, A's rating should carry
    # more of that observation and have higher reliability.
    matches = pd.DataFrame([
        _match("X", "Y", 60, 60, 1500, 1500),
        _match("A", "C", 70, 60, 1900, 1500),
        _match("B", "D", 70, 60, 1100, 1500),
        _match("A", "B", 60, 60, 1500, 1500),
    ])

    result = _surface_adjusted_serve_strength(matches)

    assert result.loc[0, "surface_serve_strength_w"] == 0.62
    assert result.loc[0, "surface_strength_reliability_w"] == 0.0
    assert result.loc[3, "surface_serve_strength_w"] > result.loc[3, "surface_serve_strength_l"]
    assert result.loc[3, "surface_strength_reliability_w"] > result.loc[3, "surface_strength_reliability_l"]


def test_live_predictor_uses_surface_strength_columns():
    feature_df = pd.DataFrame([{
        "winner_name": "A", "loser_name": "B", "surface": "Hard",
        "tourney_date": pd.Timestamp("2026-08-31"),
        "elo_pre_w": 1600, "elo_pre_l": 1400,
        "elo_surf_pre_w": 1650, "elo_surf_pre_l": 1350,
        "surface_serve_strength_w": .68, "surface_serve_strength_l": .59,
        "surface_return_strength_w": .41, "surface_return_strength_l": .34,
        "surface_strength_reliability_w": .70, "surface_strength_reliability_l": .20,
    }])
    predictor = MatchPredictor(
        model=None,
        feature_names=[
            "surface_serve_strength_diff", "surface_return_strength_diff",
            "surface_strength_reliability_diff",
        ],
        features_df=feature_df,
    )

    vector = predictor.build_feature_vector("A", "B", "Hard")

    assert vector.shape == (1, 3)
    np.testing.assert_allclose(vector, [[.09, .07, .50]])
