from __future__ import annotations

import math

import numpy as np
import pandas as pd

from tennis_analytics.analytics import (
    conditional_unconditional_probability,
    flag_upsets,
    surface_specialist_badge,
)
from tennis_analytics.data_contract import (
    ForecastSnapshot,
    ObservationStore,
    PlayerIdentityResolver,
    abstention_reason,
    normalize_match_status,
)
from tennis_analytics.market import BetTracker, devig_two_way, find_value_bets
from tennis_analytics.point_model import PlayerPointProfile, estimate_serve_point_probability
from tennis_analytics.scoring import (
    TennisRules,
    hold_probability,
    match_distribution,
    match_state_probability,
    set_score_distribution,
    tiebreak_win_probability,
)
from tennis_analytics.simulation import simulate_draw
from tennis_analytics.validation import expanding_tournament_splits, release_gate


def test_hold_probability_is_stable_and_monotonic():
    values = [hold_probability(p) for p in np.linspace(0, 1, 101)]
    assert values[0] == 0
    assert values[-1] == 1
    assert all(a <= b for a, b in zip(values, values[1:]))
    assert math.isclose(hold_probability(0.5), 0.5, abs_tol=1e-12)


def test_scoring_distributions_sum_and_respect_symmetry():
    set_scores = set_score_distribution(.64, .60)
    assert math.isclose(sum(set_scores.values()), 1.0, rel_tol=1e-9)
    assert math.isclose(tiebreak_win_probability(.62, .62, 0), .5, abs_tol=.02)
    match = match_distribution(.64, .60, TennisRules(best_of=3))
    assert math.isclose(match["p1_win"] + match["p2_win"], 1.0, abs_tol=1e-9)
    assert math.isclose(sum(match["match_score"].values()), 1.0, abs_tol=1e-9)
    assert match_state_probability(.64, .60, 2, 0, TennisRules(best_of=3)) == 1.0


def test_canonical_forecast_and_observation_alignment(tmp_path):
    forecast = ForecastSnapshot(
        match_id="m1", player_a_id="a", player_b_id="b", probability_a=.61,
        prediction_time="2026-08-12T12:00:00Z", model_version="v1",
    )
    assert [row["target_probability"] for row in forecast.both_orientations()] == [.61, .39]
    store = ObservationStore(tmp_path)
    store.append_price(
        match_id="m1", bookmaker="Book", market="h2h", player_a_odds=1.8,
        player_b_odds=2.1, source="test", observed_at="2026-08-12T11:55:00Z",
    )
    store.append_forecast(forecast)
    aligned = store.aligned_forecasts_and_prices(max_age_minutes=10)
    assert aligned.iloc[0]["reliable"]
    assert aligned.iloc[0]["price_age_minutes"] == 5


def test_identity_conflicts_and_status_semantics():
    resolver = PlayerIdentityResolver()
    resolver.add_alias("p1", "Alex Lee", source="tml")
    resolver.add_alias("p2", "Alex Lee", source="book")
    assert resolver.resolve("Alex Lee") == (None, "conflict")
    assert not resolver.conflicts().empty
    assert normalize_match_status(None, "W/O") == "walkover"
    assert normalize_match_status(None, "3-6 RET") == "retired"
    assert abstention_reason("conflict", "2026-08-12T12:00:00Z") == "identity_conflict"


def test_value_filter_and_bet_clv(tmp_path):
    market_a, market_b = devig_two_way(2.0, 2.0)
    assert (market_a, market_b) == (.5, .5)
    picks = find_value_bets(pd.DataFrame([{
        "model_probability": .56, "decimal_odds": 2.0, "opponent_decimal_odds": 2.0,
    }]))
    assert len(picks) == 1
    tracker = BetTracker(tmp_path / "bets.csv")
    bet_id = tracker.record_pick("m1", "A", 2.1, .56)
    tracker.settle(bet_id, "win", closing_odds=1.9)
    summary = tracker.summary()
    assert summary["profit"] == 1.1
    assert summary["mean_clv"] > 0


def test_draw_simulation_is_reproducible_and_normalized():
    players = ["A", "B", "C", "D"]
    result = simulate_draw(players, lambda p1, p2: .7 if p1 < p2 else .3, n_sim=2_000, seed=4)
    assert math.isclose(result["champion"].sum(), 1.0, abs_tol=1e-12)
    assert (result["finalist"] >= result["champion"]).all()


def test_analytics_and_retirement_probabilities():
    matches = pd.DataFrame([
        {"tourney_date": pd.Timestamp("2026-01-01"), "surface": "Clay", "winner_name": "A", "loser_name": "B", "winner_rank": 60, "loser_rank": 10},
        {"tourney_date": pd.Timestamp("2026-01-02"), "surface": "Clay", "winner_name": "A", "loser_name": "C", "winner_rank": 55, "loser_rank": 20},
        {"tourney_date": pd.Timestamp("2026-01-03"), "surface": "Hard", "winner_name": "D", "loser_name": "A", "winner_rank": 5, "loser_rank": 50},
    ])
    assert len(flag_upsets(matches)) == 2
    risk = conditional_unconditional_probability(.6, .1, .2)
    assert 0 <= risk["unconditional_p1"] <= 1
    point = estimate_serve_point_probability(
        PlayerPointProfile(.64, .38, sample_points=1_000),
        PlayerPointProfile(.62, .39, sample_points=1_000), surface_speed=80,
    )
    assert .35 <= point <= .85


def test_forward_splits_and_release_gate():
    rows = []
    for tournament in range(8):
        rows.append({"tourney_id": str(tournament), "tourney_date": pd.Timestamp("2020-01-01") + pd.Timedelta(days=tournament)})
    folds = expanding_tournament_splits(
        pd.DataFrame(rows), min_train_tournaments=2, gap_tournaments=1, calibration_tournaments=1,
    )
    assert folds
    gate = release_gate(
        timestamped_forecasts=2_000, liquid_market_bets=500, mean_clv=.01,
        model_log_loss=.55, market_log_loss=.58, stable_segments=True,
    )
    assert gate["passed"] and gate["mode"] == "release"
