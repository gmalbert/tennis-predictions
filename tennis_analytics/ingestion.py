"""Jeff Sackmann history ingestion and derived serve/H2H stores."""

from __future__ import annotations

from io import StringIO
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests


SACKMANN_REPOS = {
    "ATP": "https://raw.githubusercontent.com/JeffSackmann/tennis_atp/master",
    "WTA": "https://raw.githubusercontent.com/JeffSackmann/tennis_wta/master",
}


def fetch_sackmann_matches(
    year: int,
    tour: str = "ATP",
    data_dir: str | Path = "data_files/sackmann",
    session: requests.Session | None = None,
) -> pd.DataFrame:
    tour = tour.upper()
    if tour not in SACKMANN_REPOS:
        raise ValueError("tour must be ATP or WTA")
    filename = f"{tour.lower()}_matches_{int(year)}.csv"
    url = f"{SACKMANN_REPOS[tour]}/{filename}"
    client = session or requests.Session()
    response = client.get(url, timeout=30)
    response.raise_for_status()
    frame = pd.read_csv(StringIO(response.text), low_memory=False)
    frame["tour"] = tour
    frame["source"] = "jeff_sackmann"
    frame["source_url"] = url
    target = Path(data_dir)
    target.mkdir(parents=True, exist_ok=True)
    try:
        frame.to_parquet(target / filename.replace(".csv", ".parquet"), index=False)
    except ImportError:
        frame.to_csv(target / filename, index=False)
    return frame


def build_player_surface_features(matches: pd.DataFrame, player: str) -> dict[str, float | int]:
    rows = matches[(matches["winner_name"] == player) | (matches["loser_name"] == player)]
    output: dict[str, float | int] = {}
    for surface in ("Hard", "Clay", "Grass", "Carpet"):
        group = rows[rows["surface"].astype(str).str.casefold() == surface.casefold()]
        wins = int((group["winner_name"] == player).sum())
        opponents = group["loser_rank"].where(group["winner_name"] == player, group["winner_rank"])
        output[f"win_pct_{surface.lower()}"] = wins / len(group) if len(group) else 0.0
        output[f"games_{surface.lower()}"] = int(len(group))
        output[f"avg_opponent_rank_{surface.lower()}"] = float(pd.to_numeric(opponents, errors="coerce").mean()) if len(group) else float("nan")
    return output


def build_serve_features(matches: pd.DataFrame, player: str, n: int = 10) -> dict[str, float | None]:
    recent = (
        matches[(matches["winner_name"] == player) | (matches["loser_name"] == player)]
        .sort_values("tourney_date", ascending=False)
        .head(n)
    )
    accum: dict[str, list[float]] = {
        "ace_rate": [], "df_rate": [], "first_serve_pct": [],
        "first_serve_win_pct": [], "second_serve_win_pct": [],
        "break_points_saved_pct": [], "return_win_pct": [],
        "break_points_converted_pct": [], "tiebreak_win_pct": [],
    }
    for _, row in recent.iterrows():
        prefix, opponent = ("w", "l") if row["winner_name"] == player else ("l", "w")
        def num(column: str) -> float | None:
            value = pd.to_numeric(pd.Series([row.get(column)]), errors="coerce").iloc[0]
            return None if pd.isna(value) else float(value)
        svpt, aces, dfs = num(f"{prefix}_svpt"), num(f"{prefix}_ace"), num(f"{prefix}_df")
        first_in = num(f"{prefix}_1stIn")
        first_won, second_won = num(f"{prefix}_1stWon"), num(f"{prefix}_2ndWon")
        bp_saved, bp_faced = num(f"{prefix}_bpSaved"), num(f"{prefix}_bpFaced")
        opp_svpt = num(f"{opponent}_svpt")
        opp_first_won, opp_second_won = num(f"{opponent}_1stWon"), num(f"{opponent}_2ndWon")
        for key, numerator, denominator in (
            ("ace_rate", aces, svpt), ("df_rate", dfs, svpt),
            ("first_serve_pct", first_in, svpt),
            ("first_serve_win_pct", first_won, first_in),
            ("second_serve_win_pct", second_won, None if svpt is None or first_in is None else svpt - first_in),
            ("break_points_saved_pct", bp_saved, bp_faced),
        ):
            if numerator is not None and denominator is not None and denominator > 0:
                accum[key].append(numerator / denominator)
        if opp_svpt and opp_first_won is not None and opp_second_won is not None:
            accum["return_win_pct"].append(1.0 - (opp_first_won + opp_second_won) / opp_svpt)
        if bp_faced is not None and bp_saved is not None and bp_faced > 0:
            accum["break_points_converted_pct"].append((bp_faced - bp_saved) / bp_faced)
        score = str(row.get("score", ""))
        tiebreaks = score.count("(")
        if tiebreaks:
            player_won_match = row["winner_name"] == player
            accum["tiebreak_win_pct"].append(1.0 if player_won_match else 0.0)
    return {key: float(sum(values) / len(values)) if values else None for key, values in accum.items()}


def build_h2h_database(matches: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, match in matches.iterrows():
        for p1, p2, won in (
            (match["winner_name"], match["loser_name"], 1),
            (match["loser_name"], match["winner_name"], 0),
        ):
            rows.append(
                {
                    "p1": p1,
                    "p2": p2,
                    "surface": match.get("surface", "Unknown"),
                    "round": match.get("round", "Unknown"),
                    "tourney_level": match.get("tourney_level", "Unknown"),
                    "date": match.get("tourney_date"),
                    "won": won,
                }
            )
    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    return (
        frame.groupby(["p1", "p2", "surface", "round", "tourney_level"], dropna=False)
        .agg(wins=("won", "sum"), matches=("won", "size"), last_meeting=("date", "max"))
        .reset_index()
    )


def fetch_history(years: Iterable[int], tours: Iterable[str] = ("ATP", "WTA")) -> pd.DataFrame:
    frames = [fetch_sackmann_matches(year, tour) for tour in tours for year in years]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
