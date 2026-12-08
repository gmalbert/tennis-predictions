"""Monte Carlo draw simulation and tournament outright utilities."""

from __future__ import annotations

from collections import defaultdict
from typing import Callable, Sequence

import numpy as np
import pandas as pd


def _validate_players(players: Sequence[str]) -> int:
    count = len(players)
    if count < 2 or count & (count - 1):
        raise ValueError("draw length must be a power of two and at least two")
    if len(set(players)) != count:
        raise ValueError("draw players must be unique")
    return int(np.log2(count))


def simulate_draw(
    players: Sequence[str],
    win_probability: Callable[[str, str], float],
    n_sim: int = 10_000,
    seed: int | None = 42,
) -> pd.DataFrame:
    """Simulate a complete single-elimination draw.

    Output always includes reach probabilities for every round plus champion,
    finalist, semifinal, and quarterfinal columns where those stages exist.
    """
    rounds = _validate_players(players)
    if n_sim <= 0:
        raise ValueError("n_sim must be positive")
    rng = np.random.default_rng(seed)
    reached: dict[str, np.ndarray] = {player: np.zeros(rounds + 1, dtype=int) for player in players}

    for _ in range(n_sim):
        current = list(players)
        for player in current:
            reached[player][0] += 1
        round_index = 1
        while len(current) > 1:
            nxt: list[str] = []
            for i in range(0, len(current), 2):
                p1, p2 = current[i], current[i + 1]
                probability = float(win_probability(p1, p2))
                if not 0.0 <= probability <= 1.0:
                    raise ValueError("win_probability must return values in [0, 1]")
                winner = p1 if rng.random() < probability else p2
                nxt.append(winner)
                reached[winner][round_index] += 1
            current = nxt
            round_index += 1

    output = []
    for player in players:
        probabilities = reached[player] / n_sim
        row: dict[str, float | str] = {"player": player}
        for idx, probability in enumerate(probabilities):
            row[f"reach_round_{idx + 1}"] = float(probability)
        row["champion"] = float(probabilities[-1])
        row["finalist"] = float(probabilities[-2]) if rounds >= 1 else 1.0
        row["semifinal"] = float(probabilities[-3]) if rounds >= 2 else 1.0
        row["quarterfinal"] = float(probabilities[-4]) if rounds >= 3 else 1.0
        output.append(row)
    return pd.DataFrame(output).sort_values("champion", ascending=False).reset_index(drop=True)


def quarter_probabilities(
    players: Sequence[str],
    win_probability: Callable[[str, str], float],
    n_sim: int = 10_000,
    seed: int | None = 42,
) -> pd.DataFrame:
    """Add a draw-quarter label to complete bracket simulation results."""
    frame = simulate_draw(players, win_probability, n_sim=n_sim, seed=seed)
    section_size = max(1, len(players) // 4)
    quarter_map = {player: min(index // section_size + 1, 4) for index, player in enumerate(players)}
    frame["quarter"] = frame["player"].map(quarter_map)
    return frame


def projected_draw_path(
    players: Sequence[str],
    target: str,
    win_probability: Callable[[str, str], float],
) -> pd.DataFrame:
    """Deterministic most-likely path with target win probabilities by round."""
    _validate_players(players)
    if target not in players:
        raise ValueError(f"{target} is not in the draw")
    current = list(players)
    target_alive = True
    rows = []
    round_number = 1
    while len(current) > 1 and target_alive:
        nxt: list[str] = []
        for i in range(0, len(current), 2):
            p1, p2 = current[i], current[i + 1]
            p = float(win_probability(p1, p2))
            winner = p1 if p >= 0.5 else p2
            if target in (p1, p2):
                opponent = p2 if target == p1 else p1
                target_prob = p if target == p1 else 1.0 - p
                rows.append(
                    {
                        "round": round_number,
                        "opponent": opponent,
                        "win_probability": target_prob,
                        "favored": target_prob >= 0.5,
                    }
                )
                if winner != target:
                    target_alive = False
            nxt.append(winner)
        current = nxt
        round_number += 1
    return pd.DataFrame(rows)


def outright_probabilities_from_strength(
    entrants: pd.DataFrame,
    n_sim: int = 10_000,
    seed: int | None = 42,
) -> pd.DataFrame:
    """Convenience outright model from weighted Elo/draw/form/fatigue strength."""
    required = {"player", "surface_elo"}
    missing = required - set(entrants.columns)
    if missing:
        raise ValueError(f"entrants missing: {sorted(missing)}")
    frame = entrants.copy().reset_index(drop=True)
    columns = {
        "surface_elo": (1.0, 1500.0),
        "draw_difficulty": (-180.0, 0.5),
        "fatigue": (-10.0, 0.0),
        "momentum": (1.2, 50.0),
        "ranking": (-0.5, 100.0),
    }
    strength = np.zeros(len(frame))
    for column, (weight, default) in columns.items():
        values = pd.to_numeric(frame.get(column, default), errors="coerce").fillna(default)
        strength += weight * values.to_numpy()
    ratings = dict(zip(frame["player"].astype(str), strength))

    def probability(p1: str, p2: str) -> float:
        return float(1.0 / (1.0 + 10.0 ** ((ratings[p2] - ratings[p1]) / 400.0)))

    return simulate_draw(frame["player"].astype(str).tolist(), probability, n_sim=n_sim, seed=seed)
