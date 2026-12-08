"""Serve/return matchup model with environment and cold-start priors."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import poisson


@dataclass(frozen=True)
class PlayerPointProfile:
    serve_points_won: float | None = None
    return_points_won: float | None = None
    ace_rate: float | None = None
    double_fault_rate: float | None = None
    handedness: str = "U"
    shot_tolerance: float = 0.5
    sample_points: int = 0
    level: str = "tour"


LEVEL_PRIORS = {
    "tour": (0.620, 0.380),
    "challenger": (0.605, 0.395),
    "qualifier": (0.595, 0.405),
    "itf": (0.585, 0.415),
    "junior": (0.575, 0.425),
}


def hierarchical_profile(profile: PlayerPointProfile, prior_points: int = 300) -> tuple[float, float]:
    """Shrink sparse qualifiers/juniors/ITF players toward level priors."""
    prior_serve, prior_return = LEVEL_PRIORS.get(profile.level.lower(), LEVEL_PRIORS["qualifier"])
    sample = max(int(profile.sample_points), 0)
    weight = sample / (sample + max(prior_points, 1))
    serve = prior_serve if profile.serve_points_won is None else weight * profile.serve_points_won + (1 - weight) * prior_serve
    ret = prior_return if profile.return_points_won is None else weight * profile.return_points_won + (1 - weight) * prior_return
    return float(np.clip(serve, .40, .85)), float(np.clip(ret, .15, .60))


def estimate_serve_point_probability(
    server: PlayerPointProfile,
    returner: PlayerPointProfile,
    *,
    surface_speed: float = 50.0,
    altitude_m: float = 0.0,
    temperature_c: float = 22.0,
    wind_kph: float = 8.0,
    ball_speed_index: float = 0.0,
    fatigue_index: float = 0.0,
    pressure_state: float = 0.0,
) -> float:
    """Blend player serve, opponent return, surface, ball, weather, and state."""
    serve, _ = hierarchical_profile(server)
    _, opponent_return = hierarchical_profile(returner)
    matchup = 0.5 * serve + 0.5 * (1.0 - opponent_return)
    environment = (
        (float(surface_speed) - 50.0) * 0.00045
        + np.clip(float(altitude_m), 0, 3000) * 0.000006
        + (float(temperature_c) - 22.0) * 0.0003
        - max(float(wind_kph) - 8.0, 0.0) * 0.0004
        + float(ball_speed_index) * 0.004
    )
    handedness = 0.004 if server.handedness.upper() == "L" and returner.handedness.upper() == "R" else 0.0
    tolerance_matchup = 0.006 * (
        np.clip(float(server.shot_tolerance), 0, 1)
        - np.clip(float(returner.shot_tolerance), 0, 1)
    )
    state = -0.018 * np.clip(float(fatigue_index), 0, 1) - 0.008 * np.clip(float(pressure_state), -1, 1)
    return float(np.clip(matchup + environment + handedness + tolerance_matchup + state, 0.35, 0.85))


def count_market_distribution(
    profile: PlayerPointProfile,
    opponent: PlayerPointProfile,
    expected_service_points: float,
    surface_speed: float = 50.0,
    max_count: int = 30,
) -> dict[str, dict[int, float] | float]:
    """Surface/opponent-conditioned Poisson markets for aces and double faults."""
    speed_factor = 1.0 + (float(surface_speed) - 50.0) / 250.0
    return_factor = 1.0 + (hierarchical_profile(opponent)[1] - .38) * .8
    ace_rate = profile.ace_rate if profile.ace_rate is not None else .075
    df_rate = profile.double_fault_rate if profile.double_fault_rate is not None else .035
    ace_lambda = max(.01, float(expected_service_points) * ace_rate * speed_factor / return_factor)
    df_lambda = max(.01, float(expected_service_points) * df_rate * (2.0 - speed_factor))
    values = np.arange(max_count + 1)
    ace_probs = poisson.pmf(values, ace_lambda)
    df_probs = poisson.pmf(values, df_lambda)
    ace_probs[-1] += max(0.0, 1.0 - ace_probs.sum())
    df_probs[-1] += max(0.0, 1.0 - df_probs.sum())
    return {
        "expected_aces": float(ace_lambda),
        "expected_double_faults": float(df_lambda),
        "aces": dict(zip(values.tolist(), ace_probs.tolist())),
        "double_faults": dict(zip(values.tolist(), df_probs.tolist())),
    }
