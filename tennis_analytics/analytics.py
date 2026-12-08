"""Player, tour, tournament, ranking, and form analytics."""

from __future__ import annotations

from collections import defaultdict
from typing import Any
import re

import numpy as np
import pandas as pd


ROUND_ORDER = {
    "R128": 1, "R64": 2, "R32": 3, "R16": 4, "QF": 5, "SF": 6,
    "F": 7, "RR": 3, "BR": 4,
}


def _player_rows(matches: pd.DataFrame, player: str) -> pd.DataFrame:
    return matches[(matches["winner_name"] == player) | (matches["loser_name"] == player)].copy()


def compute_momentum(player: str, matches: pd.DataFrame, n: int = 8, decay: float = 0.3) -> float:
    recent = _player_rows(matches, player).sort_values("tourney_date", ascending=False).head(n)
    if recent.empty:
        return 50.0
    wins = (recent["winner_name"] == player).astype(float).to_numpy()
    weights = np.exp(-float(decay) * np.arange(len(wins)))
    return float(np.average(wins, weights=weights) * 100.0)


def player_surface_splits(matches: pd.DataFrame, player: str) -> pd.DataFrame:
    rows = _player_rows(matches, player)
    output = []
    for surface, group in rows.groupby("surface", dropna=False):
        wins = int((group["winner_name"] == player).sum())
        output.append(
            {
                "surface": str(surface),
                "matches": int(len(group)),
                "wins": wins,
                "losses": int(len(group) - wins),
                "win_rate": wins / len(group) if len(group) else np.nan,
            }
        )
    return pd.DataFrame(output).sort_values("matches", ascending=False) if output else pd.DataFrame()


def surface_specialist_badge(
    matches: pd.DataFrame,
    player: str,
    min_matches: int = 12,
    min_delta: float = 0.10,
) -> str | None:
    splits = player_surface_splits(matches, player)
    rows = _player_rows(matches, player)
    if splits.empty or rows.empty:
        return None
    overall = float((rows["winner_name"] == player).mean())
    eligible = splits[splits["matches"] >= min_matches].copy()
    if eligible.empty:
        return None
    eligible["delta"] = eligible["win_rate"] - overall
    best = eligible.sort_values(["delta", "matches"], ascending=False).iloc[0]
    if float(best["delta"]) < min_delta:
        return None
    surface = str(best["surface"]).title()
    suffix = "Court Specialist" if surface in {"Clay", "Grass"} else "Specialist"
    return f"{surface} {suffix}"


def ranking_history(matches: pd.DataFrame, player: str) -> pd.DataFrame:
    rows = _player_rows(matches, player).sort_values("tourney_date")
    if rows.empty:
        return pd.DataFrame(columns=["date", "ranking", "elo", "surface_elo"])
    output = []
    for _, row in rows.iterrows():
        won = row["winner_name"] == player
        output.append(
            {
                "date": row["tourney_date"],
                "ranking": row.get("winner_rank" if won else "loser_rank"),
                "elo": row.get("elo_pre_w" if won else "elo_pre_l"),
                "surface_elo": row.get("elo_surf_pre_w" if won else "elo_surf_pre_l"),
            }
        )
    return pd.DataFrame(output).drop_duplicates("date", keep="last")


def h2h_comparison(matches: pd.DataFrame, p1: str, p2: str, surface: str | None = None) -> dict[str, Any]:
    mask = (
        ((matches["winner_name"] == p1) & (matches["loser_name"] == p2))
        | ((matches["winner_name"] == p2) & (matches["loser_name"] == p1))
    )
    rows = matches[mask].copy()
    if surface and surface != "All":
        rows = rows[rows["surface"].astype(str).str.casefold() == surface.casefold()]
    p1_wins = int((rows["winner_name"] == p1).sum())
    return {
        "player1": p1,
        "player2": p2,
        "surface": surface or "All",
        "matches": int(len(rows)),
        "p1_wins": p1_wins,
        "p2_wins": int(len(rows) - p1_wins),
        "p1_win_rate": p1_wins / len(rows) if len(rows) else 0.5,
        "meetings": rows.sort_values("tourney_date", ascending=False),
    }


def player_profile(matches: pd.DataFrame, player: str) -> dict[str, Any]:
    rows = _player_rows(matches, player).sort_values("tourney_date", ascending=False)
    if rows.empty:
        return {}
    wins = int((rows["winner_name"] == player).sum())
    tournaments = (
        rows.groupby(["tourney_name", rows["tourney_date"].dt.year.rename("year")])
        .agg(matches=("winner_name", "size"), wins=("winner_name", lambda s: int((s == player).sum())))
        .reset_index()
        .sort_values(["year", "tourney_name"], ascending=[False, True])
    )
    return {
        "player": player,
        "matches": int(len(rows)),
        "wins": wins,
        "win_rate": wins / len(rows),
        "momentum": compute_momentum(player, matches),
        "specialist_badge": surface_specialist_badge(matches, player),
        "ranking_history": ranking_history(matches, player),
        "surface_splits": player_surface_splits(matches, player),
        "recent_results": rows.head(20),
        "tournament_history": tournaments,
    }


def latest_player_ratings(matches: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for side in ("winner", "loser"):
        available = {
            "tourney_date": "date",
            f"{side}_id": "player_id",
            f"{side}_name": "player",
            f"{side}_rank": "ranking",
            f"elo_pre_{'w' if side == 'winner' else 'l'}": "elo",
            f"elo_surf_pre_{'w' if side == 'winner' else 'l'}": "surface_elo",
            "surface": "surface",
        }
        sub = matches[[key for key in available if key in matches]].rename(columns=available)
        rows.extend(sub.to_dict("records"))
    frame = pd.DataFrame(rows).sort_values("date")
    return frame.groupby("player", as_index=False).tail(1).sort_values("elo", ascending=False).reset_index(drop=True)


def rising_stars(matches: pd.DataFrame, min_elo_gain: float = 200.0, days: int = 365) -> pd.DataFrame:
    snapshots = []
    max_date = pd.to_datetime(matches["tourney_date"]).max()
    cutoff = max_date - pd.Timedelta(days=days)
    for player in sorted(set(matches["winner_name"]).union(matches["loser_name"])):
        history = ranking_history(matches, player).dropna(subset=["elo"])
        if history.empty:
            continue
        older = history[history["date"] <= cutoff]
        baseline = older.iloc[-1] if not older.empty else history.iloc[0]
        current = history.iloc[-1]
        gain = float(current["elo"] - baseline["elo"])
        if gain >= min_elo_gain:
            snapshots.append(
                {
                    "player": player,
                    "elo_gain": gain,
                    "elo_then": float(baseline["elo"]),
                    "elo_now": float(current["elo"]),
                    "rank_now": current.get("ranking"),
                }
            )
    return pd.DataFrame(snapshots).sort_values("elo_gain", ascending=False) if snapshots else pd.DataFrame()


def flag_upsets(matches: pd.DataFrame, min_rank_gap: int = 10) -> pd.DataFrame:
    out = matches.copy()
    winner_rank = pd.to_numeric(out["winner_rank"], errors="coerce")
    loser_rank = pd.to_numeric(out["loser_rank"], errors="coerce")
    out["ranking_diff"] = winner_rank - loser_rank
    out["is_upset"] = out["ranking_diff"] >= min_rank_gap
    out["upset_magnitude"] = out["ranking_diff"].clip(lower=0)
    return out[out["is_upset"]].sort_values("upset_magnitude", ascending=False)


def surface_switch_targets(matches: pd.DataFrame, min_matches: int = 10) -> pd.DataFrame:
    players = sorted(set(matches["winner_name"]).union(matches["loser_name"]))
    output = []
    for player in players:
        splits = player_surface_splits(matches, player)
        eligible = splits[splits["matches"] >= min_matches]
        if len(eligible) < 2:
            continue
        best = eligible.loc[eligible["win_rate"].idxmax()]
        worst = eligible.loc[eligible["win_rate"].idxmin()]
        output.append(
            {
                "player": player,
                "best_surface": best["surface"],
                "best_win_rate": best["win_rate"],
                "worst_surface": worst["surface"],
                "worst_win_rate": worst["win_rate"],
                "surface_gap": best["win_rate"] - worst["win_rate"],
            }
        )
    return pd.DataFrame(output).sort_values("surface_gap", ascending=False) if output else pd.DataFrame()


def grand_slam_formbook(matches: pd.DataFrame, player: str) -> pd.DataFrame:
    slams = matches[matches["tourney_level"].astype(str).str.upper().eq("G")]
    rows = _player_rows(slams, player)
    if rows.empty:
        return pd.DataFrame()
    rows["won"] = rows["winner_name"] == player
    summary = (
        rows.groupby("round", dropna=False)
        .agg(appearances=("won", "size"), wins=("won", "sum"))
        .reset_index()
    )
    summary["round_order"] = summary["round"].map(ROUND_ORDER).fillna(0)
    summary["win_rate"] = summary["wins"] / summary["appearances"]
    return summary.sort_values("round_order").drop(columns="round_order")


def historical_champion_profile(matches: pd.DataFrame) -> pd.DataFrame:
    finals = matches[matches["round"].astype(str).eq("F")].copy()
    if finals.empty:
        return pd.DataFrame()
    columns = {
        "winner_rank": "ranking",
        "winner_age": "age",
        "elo_pre_w": "elo",
        "elo_surf_pre_w": "surface_elo",
        "recent_win_rate_w": "recent_win_rate",
        "surface_win_rate_w": "surface_win_rate",
        "matches_14d_w": "matches_last_14d",
    }
    numeric = finals[[c for c in columns if c in finals]].rename(columns=columns).apply(pd.to_numeric, errors="coerce")
    return pd.DataFrame(
        {
            "metric": numeric.columns,
            "median_champion": [numeric[c].median() for c in numeric],
            "lower_quartile": [numeric[c].quantile(0.25) for c in numeric],
            "upper_quartile": [numeric[c].quantile(0.75) for c in numeric],
        }
    )


def draw_difficulty(draw: pd.DataFrame, player: str, rankings: pd.DataFrame) -> float:
    if player not in draw["player"].values:
        raise ValueError(f"{player} is not in the draw")
    if "player_section" in draw:
        section = draw.loc[draw["player"] == player, "player_section"].iloc[0]
        opponents = draw[(draw["player_section"] == section) & (draw["player"] != player)]
    else:
        opponents = draw[draw["player"] != player]
    merged = opponents.merge(rankings[["player", "ranking"]], on="player", how="left")
    average = pd.to_numeric(merged["ranking"], errors="coerce").mean()
    return float(np.clip((200.0 - average) / 200.0, 0.0, 1.0)) if pd.notna(average) else 0.5


def fatigue_snapshot(matches: pd.DataFrame, player: str) -> dict[str, float | int]:
    rows = _player_rows(matches, player).sort_values("tourney_date")
    if rows.empty:
        return {"days_since_last": 30, "matches_14d": 0, "consecutive_days": 0, "energy": 100.0}
    last = rows.iloc[-1]
    side = "w" if last["winner_name"] == player else "l"
    matches_value = last.get(f"matches_14d_{side}")
    days_value = last.get(f"days_since_last_{side}")
    matches_14d = int(matches_value) if pd.notna(matches_value) else 0
    days_since = int(days_value or 30) if pd.notna(days_value) else 30
    unique_days = sorted(pd.to_datetime(rows["tourney_date"]).dt.normalize().unique(), reverse=True)
    consecutive = 1
    for previous, current in zip(unique_days, unique_days[1:]):
        if (previous - current).days <= 1:
            consecutive += 1
        else:
            break
    energy = np.clip(100.0 - 5.0 * matches_14d - 4.0 * max(consecutive - 1, 0) + min(days_since, 5) * 2.0, 20.0, 100.0)
    return {
        "days_since_last": days_since,
        "matches_14d": matches_14d,
        "consecutive_days": consecutive,
        "energy": float(energy),
    }


def estimate_surface_speed(matches: pd.DataFrame, tournament: str | None = None) -> dict[str, float | str]:
    rows = matches.copy()
    if tournament:
        rows = rows[rows["tourney_name"].astype(str).str.casefold() == tournament.casefold()]
    ace_cols = [c for c in ("w_ace", "l_ace") if c in rows]
    svpt_cols = [c for c in ("w_svpt", "l_svpt") if c in rows]
    if ace_cols and svpt_cols:
        aces = rows[ace_cols].apply(pd.to_numeric, errors="coerce").sum(axis=1)
        points = rows[svpt_cols].apply(pd.to_numeric, errors="coerce").sum(axis=1)
        ace_rate = float((aces / points.replace(0, np.nan)).mean())
    else:
        first = pd.to_numeric(rows.get("serve_1stWon_w", pd.Series(dtype=float)), errors="coerce")
        second = pd.to_numeric(rows.get("serve_2ndWon_w", pd.Series(dtype=float)), errors="coerce")
        ace_rate = float(((first + second) / 200.0).mean()) if len(first) else 0.6
    score = float(np.clip(100.0 * (ace_rate - 0.03) / 0.12, 0.0, 100.0))
    label = "Fast" if score >= 67 else "Medium" if score >= 34 else "Slow"
    return {"speed_score": score, "label": label, "ace_rate_proxy": ace_rate}


def retirement_risk(
    age: float,
    career_retirement_rate: float,
    match_num_this_tournament: int = 1,
    days_since_last_match: int = 7,
    consecutive_match_minutes: float = 0.0,
    known_injury: bool = False,
) -> float:
    base = max(float(career_retirement_rate), 0.002)
    fatigue = 1.0 + max(match_num_this_tournament - 1, 0) * 0.05 + max(consecutive_match_minutes - 180, 0) / 1500
    rest = 1.0 + max(3 - days_since_last_match, 0) * 0.08
    age_factor = 1.0 + max(float(age) - 30.0, 0.0) * 0.03
    injury = 2.25 if known_injury else 1.0
    return float(np.clip(base * fatigue * rest * age_factor * injury, 0.0, 0.35))


def conditional_unconditional_probability(
    p1_conditional: float,
    p1_retirement_risk: float,
    p2_retirement_risk: float,
) -> dict[str, float]:
    p = float(np.clip(p1_conditional, 0.0, 1.0))
    r1, r2 = np.clip([p1_retirement_risk, p2_retirement_risk], 0.0, 1.0)
    completion = (1.0 - r1) * (1.0 - r2)
    p1_unconditional = completion * p + (1.0 - r1) * r2
    unresolved = r1 * r2
    return {
        "conditional_on_completion_p1": p,
        "unconditional_p1": float(p1_unconditional + 0.5 * unresolved),
        "completion_probability": float(completion),
        "no_contest_probability": float(unresolved),
    }


def career_retirement_dashboard(matches: pd.DataFrame, min_age: float = 35.0) -> pd.DataFrame:
    players = []
    for name in sorted(set(matches["winner_name"]).union(matches["loser_name"])):
        rows = _player_rows(matches, name).sort_values("tourney_date")
        if rows.empty:
            continue
        last = rows.iloc[-1]
        side = "winner" if last["winner_name"] == name else "loser"
        age = pd.to_numeric(pd.Series([last.get(f"{side}_age")]), errors="coerce").iloc[0]
        if pd.isna(age) or age < min_age:
            continue
        recent = rows.tail(20)
        previous = rows.iloc[-40:-20]
        recent_wr = float((recent["winner_name"] == name).mean())
        previous_wr = float((previous["winner_name"] == name).mean()) if len(previous) else recent_wr
        decline = previous_wr - recent_wr
        projected_years = float(np.clip(4.0 - (age - 35.0) * 0.45 - max(decline, 0) * 3.0, 0.25, 4.0))
        probability = float(np.clip(0.10 + (age - 35.0) * 0.08 + max(decline, 0) * 0.8, 0.05, 0.95))
        players.append(
            {
                "player": name,
                "age": age,
                "recent_win_rate": recent_wr,
                "performance_decline": decline,
                "projected_competitive_years": projected_years,
                "retirement_probability_12m": probability,
            }
        )
    return pd.DataFrame(players).sort_values("retirement_probability_12m", ascending=False) if players else pd.DataFrame()


def parse_score_games(score: str) -> tuple[int, int]:
    p1 = p2 = 0
    for token in str(score).split():
        match = re.match(r"(\d+)-(\d+)", token)
        if match:
            p1 += int(match.group(1))
            p2 += int(match.group(2))
    return p1, p2


def race_to_finals(matches: pd.DataFrame, qualification_places: int = 8) -> pd.DataFrame:
    """Season race proxy with trajectory and projected qualification probability."""
    data = matches.copy()
    data["tourney_date"] = pd.to_datetime(data["tourney_date"])
    current_year = int(data["tourney_date"].dt.year.max())
    season = data[data["tourney_date"].dt.year == current_year]
    level_points = {"G": 400, "M": 240, "1000": 240, "500": 120, "250": 60, "A": 75, "F": 100}
    points: dict[str, float] = defaultdict(float)
    appearances: dict[str, int] = defaultdict(int)
    for _, row in season.iterrows():
        level = str(row.get("tourney_level", "A")).upper()
        value = level_points.get(level, 50)
        round_value = ROUND_ORDER.get(str(row.get("round", "R32")), 2)
        points[str(row["winner_name"])] += value * (1.0 + round_value / 7.0)
        points[str(row["loser_name"])] += value * 0.35 * (1.0 + round_value / 7.0)
        appearances[str(row["winner_name"])] += 1
        appearances[str(row["loser_name"])] += 1
    output = pd.DataFrame(
        [{"player": player, "race_points_proxy": value, "matches": appearances[player]} for player, value in points.items()]
    ).sort_values("race_points_proxy", ascending=False).reset_index(drop=True)
    if output.empty:
        return output
    output["race_rank"] = np.arange(1, len(output) + 1)
    cutoff = output.iloc[min(qualification_places - 1, len(output) - 1)]["race_points_proxy"]
    scale = max(float(output["race_points_proxy"].std()), 1.0) / 3.0
    output["qualification_probability"] = 1.0 / (1.0 + np.exp(-(output["race_points_proxy"] - cutoff) / scale))
    return output
