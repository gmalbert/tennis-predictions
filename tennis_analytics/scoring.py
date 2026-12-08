"""Point-to-match tennis scoring primitives.

The public functions accept *serve-point* probabilities.  They convert those
probabilities through tennis game, set, and match rules instead of treating a
match as a single Bernoulli trial.  The state-machine boundaries live here so
best-of and tiebreak variants are explicit and testable.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import comb

import numpy as np


def _probability(value: float, name: str = "probability") -> float:
    value = float(value)
    if not np.isfinite(value) or not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be finite and between 0 and 1")
    return value


def hold_probability(p: float) -> float:
    """Exact probability that a server holds from 0-0 under advantage scoring."""
    p = _probability(p, "serve-point probability")
    if p in (0.0, 1.0):
        return p
    q = 1.0 - p
    pre_deuce = p**4 * (1.0 + 4.0 * q + 10.0 * q**2)
    reach_deuce = 20.0 * p**3 * q**3
    win_from_deuce = p * p / (1.0 - 2.0 * p * q)
    return float(np.clip(pre_deuce + reach_deuce * win_from_deuce, 0.0, 1.0))


@dataclass(frozen=True)
class TennisRules:
    """Rule variants needed by the production scoring state machine."""

    best_of: int = 3
    games_to_win_set: int = 6
    tiebreak_at: int | None = 6
    tiebreak_points: int = 7
    final_set_tiebreak_at: int | None = 6

    def __post_init__(self) -> None:
        if self.best_of <= 0 or self.best_of % 2 == 0:
            raise ValueError("best_of must be a positive odd number")
        if self.games_to_win_set < 1:
            raise ValueError("games_to_win_set must be positive")
        if self.tiebreak_points < 2:
            raise ValueError("tiebreak_points must be at least 2")

    @property
    def sets_to_win(self) -> int:
        return self.best_of // 2 + 1


def _tiebreak_server(point_index: int, first_server: int) -> int:
    if point_index == 0:
        return first_server
    switches = ((point_index - 1) // 2) % 2
    return 1 - first_server if switches == 0 else first_server


def tiebreak_win_probability(
    p1_serve_point: float,
    p2_serve_point: float,
    first_server: int = 0,
    points_to_win: int = 7,
    max_points: int = 80,
) -> float:
    """P(player 1 wins a tiebreak), using the official 1-2-2 serve order.

    The probability mass not absorbed after ``max_points`` is resolved with a
    deterministic continuation approximation.  At the default cap this mass
    is negligible for realistic serve probabilities, while extreme inputs
    remain numerically stable.
    """
    p1s = _probability(p1_serve_point, "p1 serve-point probability")
    p2s = _probability(p2_serve_point, "p2 serve-point probability")
    if first_server not in (0, 1):
        raise ValueError("first_server must be 0 (player 1) or 1 (player 2)")

    states: dict[tuple[int, int], float] = {(0, 0): 1.0}
    p1_win = 0.0
    for point_index in range(max_points):
        nxt: dict[tuple[int, int], float] = {}
        server = _tiebreak_server(point_index, first_server)
        point_p = p1s if server == 0 else 1.0 - p2s
        for (a, b), mass in states.items():
            for na, nb, branch in ((a + 1, b, point_p), (a, b + 1, 1.0 - point_p)):
                branch_mass = mass * branch
                if max(na, nb) >= points_to_win and abs(na - nb) >= 2:
                    if na > nb:
                        p1_win += branch_mass
                else:
                    nxt[(na, nb)] = nxt.get((na, nb), 0.0) + branch_mass
        states = nxt
        if not states:
            break

    # Resolve vanishing tail mass using the probability of winning the next
    # two-point block from an equal score.  Non-equal states get a neutral
    # interpolation, bounded by 0/1 for pathological inputs.
    for (a, b), mass in states.items():
        idx = a + b
        p_first = p1s if _tiebreak_server(idx, first_server) == 0 else 1.0 - p2s
        p_second = p1s if _tiebreak_server(idx + 1, first_server) == 0 else 1.0 - p2s
        win2 = p_first * p_second
        lose2 = (1.0 - p_first) * (1.0 - p_second)
        deuce_p = win2 / (win2 + lose2) if win2 + lose2 else 0.5
        advantage = np.clip((a - b) / 2.0, -1.0, 1.0)
        p_tail = np.clip(deuce_p + 0.5 * advantage, 0.0, 1.0)
        p1_win += mass * p_tail
    return float(np.clip(p1_win, 0.0, 1.0))


def set_score_distribution(
    p1_serve_point: float,
    p2_serve_point: float,
    first_server: int = 0,
    rules: TennisRules | None = None,
    *,
    final_set: bool = False,
) -> dict[str, float]:
    """Return exact set-score probabilities for a standard tiebreak set."""
    rules = rules or TennisRules()
    p1_hold = hold_probability(p1_serve_point)
    p2_hold = hold_probability(p2_serve_point)
    tb_at = rules.final_set_tiebreak_at if final_set else rules.tiebreak_at
    states: dict[tuple[int, int, int], float] = {(0, 0, first_server): 1.0}
    result: dict[str, float] = {}

    # With a tiebreak, 14 transitions is enough.  Advantage sets use a wider
    # bound and collapse a tiny tail rather than risking an infinite loop.
    for _ in range(80):
        nxt: dict[tuple[int, int, int], float] = {}
        for (g1, g2, server), mass in states.items():
            if tb_at is not None and g1 == g2 == tb_at:
                tb_p = tiebreak_win_probability(
                    p1_serve_point, p2_serve_point, server, rules.tiebreak_points
                )
                result[f"{g1 + 1}-{g2}"] = result.get(f"{g1 + 1}-{g2}", 0.0) + mass * tb_p
                result[f"{g1}-{g2 + 1}"] = result.get(f"{g1}-{g2 + 1}", 0.0) + mass * (1.0 - tb_p)
                continue

            game_p = p1_hold if server == 0 else 1.0 - p2_hold
            for ng1, ng2, branch in (
                (g1 + 1, g2, game_p),
                (g1, g2 + 1, 1.0 - game_p),
            ):
                branch_mass = mass * branch
                terminal = (
                    max(ng1, ng2) >= rules.games_to_win_set
                    and abs(ng1 - ng2) >= 2
                )
                if terminal:
                    key = f"{ng1}-{ng2}"
                    result[key] = result.get(key, 0.0) + branch_mass
                else:
                    key_state = (ng1, ng2, 1 - server)
                    nxt[key_state] = nxt.get(key_state, 0.0) + branch_mass
        states = nxt
        if not states:
            break

    # Only no-tiebreak advantage sets should retain mass here.  Attribute it
    # by current lead so the returned distribution always sums to one.
    for (g1, g2, _), mass in states.items():
        key = f"{g1 + 2}-{g2}" if g1 >= g2 else f"{g1}-{g2 + 2}"
        result[key] = result.get(key, 0.0) + mass
    total = sum(result.values())
    return {key: value / total for key, value in sorted(result.items())} if total else {}


def _set_summary(
    p1_serve_point: float,
    p2_serve_point: float,
    rules: TennisRules,
) -> tuple[float, float, dict[str, float]]:
    distributions = [
        set_score_distribution(p1_serve_point, p2_serve_point, starter, rules)
        for starter in (0, 1)
    ]
    merged: dict[str, float] = {}
    for dist in distributions:
        for score, prob in dist.items():
            merged[score] = merged.get(score, 0.0) + 0.5 * prob
    p1_set = sum(prob for score, prob in merged.items() if int(score.split("-")[0]) > int(score.split("-")[1]))
    expected_games = sum(
        (int(score.split("-")[0]) + int(score.split("-")[1])) * prob
        for score, prob in merged.items()
    )
    return p1_set, expected_games, merged


def match_distribution(
    p1_serve_point: float,
    p2_serve_point: float,
    rules: TennisRules | None = None,
) -> dict[str, object]:
    """Return match, straight-set, expected-set, and exact set-score outputs."""
    rules = rules or TennisRules()
    p_set, expected_games_set, set_scores = _set_summary(
        p1_serve_point, p2_serve_point, rules
    )
    needed = rules.sets_to_win
    p1_match = 0.0
    scorelines: dict[str, float] = {}
    expected_sets = 0.0
    for p1_sets in range(needed):
        played = needed + p1_sets
        probability = comb(played - 1, p1_sets) * p_set**needed * (1.0 - p_set) ** p1_sets
        scorelines[f"{needed}-{p1_sets}"] = probability
        p1_match += probability
        expected_sets += played * probability
    for p2_sets in range(needed):
        played = needed + p2_sets
        probability = comb(played - 1, p2_sets) * (1.0 - p_set) ** needed * p_set**p2_sets
        scorelines[f"{p2_sets}-{needed}"] = probability
        expected_sets += played * probability

    straight = scorelines.get(f"{needed}-0", 0.0) + scorelines.get(f"0-{needed}", 0.0)
    return {
        "p1_win": float(p1_match),
        "p2_win": float(1.0 - p1_match),
        "p1_set_win": float(p_set),
        "straight_sets": float(straight),
        "p1_straight_sets": float(scorelines.get(f"{needed}-0", 0.0)),
        "p2_straight_sets": float(scorelines.get(f"0-{needed}", 0.0)),
        "expected_sets": float(expected_sets),
        "expected_games": float(expected_sets * expected_games_set),
        "match_score": scorelines,
        "set_score": set_scores,
        "explanation": (
            "Serve-point probabilities are converted to hold probabilities, "
            "then propagated through alternating service games, tiebreaks, "
            f"and a best-of-{rules.best_of} match state machine."
        ),
    }


def match_state_probability(
    p1_serve_point: float,
    p2_serve_point: float,
    p1_sets: int,
    p2_sets: int,
    rules: TennisRules | None = None,
) -> float:
    """P(player 1 wins from a between-sets live state)."""
    rules = rules or TennisRules()
    needed = rules.sets_to_win
    if p1_sets >= needed:
        return 1.0
    if p2_sets >= needed:
        return 0.0
    p_set, _, _ = _set_summary(p1_serve_point, p2_serve_point, rules)

    @lru_cache(maxsize=None)
    def solve(a: int, b: int) -> float:
        if a >= needed:
            return 1.0
        if b >= needed:
            return 0.0
        return p_set * solve(a + 1, b) + (1.0 - p_set) * solve(a, b + 1)

    return float(solve(int(p1_sets), int(p2_sets)))
