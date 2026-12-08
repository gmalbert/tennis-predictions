"""Join normalized OddsHarvester rows to TennisMyLife match results.

The join is deliberately two-stage:

1. Resolve each OddsHarvester display name to a unique TML player ID using
   surname + first-initial aliases built from TML's winner/loser columns.
2. Match completed results on UTC calendar date plus the unordered pair of TML
   player IDs. Bookmaker rows remain separate after the result enrichment.

Unresolved and ambiguous players are retained with an explicit status rather
than being silently assigned to the wrong player.
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import pandas as pd


def canonical_name_key(name: object) -> str | None:
    """Return a compact surname/first-initial alias for singles names."""
    raw = str(name or "").strip()
    if not raw or raw.lower() in {"nan", "none"} or "/" in raw:
        return None  # doubles/team rows require a separate identity model
    tokens = re.findall(r"[A-Za-zÀ-ÿ]+", raw)
    if not tokens:
        return None

    # OddsPortal abbreviations are surname followed by one or more initials:
    # ``Tirante T. A.``. TML uses ``Thiago Agustin Tirante``.
    trailing_initials = 0
    for token in reversed(tokens):
        if len(token) <= 2:
            trailing_initials += 1
        else:
            break
    if trailing_initials and len(tokens) > trailing_initials:
        surname = " ".join(tokens[:-trailing_initials])
        first_initial = tokens[-trailing_initials][0]
    elif len(tokens) >= 2:
        surname = tokens[-1]
        first_initial = tokens[0][0]
    else:
        surname = tokens[0]
        first_initial = tokens[0][0]
    letters = lambda value: re.sub(r"[^a-z]", "", value.lower())
    return f"{letters(surname)}_{letters(first_initial)}"


def build_player_index(tml_frames: Iterable[pd.DataFrame]) -> dict[str, set[str]]:
    """Build alias -> possible TML IDs, preserving collisions."""
    index: dict[str, set[str]] = defaultdict(set)
    for frame in tml_frames:
        for name_col, id_col in (("winner_name", "winner_id"), ("loser_name", "loser_id")):
            if name_col not in frame or id_col not in frame:
                continue
            for name, player_id in zip(frame[name_col], frame[id_col]):
                alias = canonical_name_key(name)
                pid = str(player_id or "").strip()
                if alias and pid and pid.lower() not in {"nan", "none"}:
                    index[alias].add(pid)
    return dict(index)


def build_player_alias_table(tml_frames: Iterable[pd.DataFrame]) -> pd.DataFrame:
    """Return a persistent alias table for audit and manual review."""
    rows: dict[tuple[str, str], dict[str, object]] = {}
    for frame in tml_frames:
        for name_col, id_col in (("winner_name", "winner_id"), ("loser_name", "loser_id")):
            if name_col not in frame or id_col not in frame:
                continue
            for name, player_id in zip(frame[name_col], frame[id_col]):
                alias = canonical_name_key(name)
                pid = str(player_id or "").strip()
                if not alias or not pid or pid.lower() in {"nan", "none"}:
                    continue
                rows[(alias, pid)] = {
                    "alias": alias,
                    "tml_player_id": pid,
                    "tml_name": str(name),
                }
    table = pd.DataFrame(rows.values(), columns=["alias", "tml_player_id", "tml_name"])
    if table.empty:
        table["candidate_count"] = pd.Series(dtype="int64")
        table["resolution"] = pd.Series(dtype="object")
        return table
    counts = table.groupby("alias")["tml_player_id"].transform("nunique")
    table["candidate_count"] = counts.astype(int)
    table["resolution"] = table["candidate_count"].map(lambda n: "unique" if n == 1 else "ambiguous")
    return table.sort_values(["alias", "tml_player_id"]).reset_index(drop=True)


def _date_key(value: object) -> str | None:
    digits = re.sub(r"[^0-9]", "", str(value or ""))
    if len(digits) == 8 and digits.startswith(("19", "20")):
        return digits
    parsed = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(parsed):
        return digits[:8] if len(digits) >= 8 else None
    return parsed.strftime("%Y%m%d")


def _resolve(alias: str | None, index: dict[str, set[str]]) -> str | None:
    candidates = index.get(alias or "", set())
    return next(iter(candidates)) if len(candidates) == 1 else None


def _resolve_status(alias: str | None, index: dict[str, set[str]]) -> tuple[str | None, str]:
    candidates = index.get(alias or "", set())
    if len(candidates) == 1:
        return next(iter(candidates)), "unique"
    if len(candidates) > 1:
        return None, "ambiguous"
    return None, "unresolved"


def join_odds_to_tml(odds: pd.DataFrame, tml: pd.DataFrame) -> pd.DataFrame:
    """Attach TML results to normalized odds rows and return all odds rows."""
    out = odds.copy()
    index = build_player_index([tml])
    out["home_alias"] = out["home_player"].map(canonical_name_key)
    out["away_alias"] = out["away_player"].map(canonical_name_key)
    home_resolution = out["home_alias"].map(lambda alias: _resolve_status(alias, index))
    away_resolution = out["away_alias"].map(lambda alias: _resolve_status(alias, index))
    out["home_player_id"] = home_resolution.map(lambda value: value[0])
    out["away_player_id"] = away_resolution.map(lambda value: value[0])
    out["home_player_resolution"] = home_resolution.map(lambda value: value[1])
    out["away_player_resolution"] = away_resolution.map(lambda value: value[1])
    out["match_date"] = out["kickoff"].map(_date_key)

    valid_ids = out["home_player_id"].notna() & out["away_player_id"].notna()
    out["match_key"] = None
    out.loc[valid_ids, "match_key"] = out.loc[valid_ids].apply(
        lambda row: f"{row.match_date}|{'|'.join(sorted([row.home_player_id, row.away_player_id]))}",
        axis=1,
    )
    out["join_status"] = "unresolved_player"
    out.loc[(out["home_player_resolution"] == "ambiguous") | (out["away_player_resolution"] == "ambiguous"), "join_status"] = "ambiguous_player"
    out.loc[out["home_player"].astype(str).str.contains("/", regex=False) | out["away_player"].astype(str).str.contains("/", regex=False), "join_status"] = "doubles_or_team"
    out.loc[valid_ids, "join_status"] = "no_result_yet"

    result = tml.copy()
    result["match_date"] = result["tourney_date"].map(_date_key)
    result["match_key"] = result.apply(
        lambda row: f"{row.match_date}|{'|'.join(sorted([str(row.winner_id), str(row.loser_id)]))}",
        axis=1,
    )
    result_cols = [
        "match_key",
        "tourney_name",
        "surface",
        "tourney_level",
        "winner_id",
        "loser_id",
        "winner_name",
        "loser_name",
        "score",
    ]
    result = result[result_cols].drop_duplicates("match_key")
    out = out.merge(result, on="match_key", how="left", suffixes=("", "_tml"))
    matched = out["winner_id"].notna()
    out.loc[matched, "join_status"] = "matched_result"
    return out.drop(columns=["home_alias", "away_alias"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Join normalized OddsHarvester rows to TennisMyLife results")
    parser.add_argument("--odds", type=Path, required=True, help="Normalized OddsHarvester CSV")
    parser.add_argument("--tml", type=Path, nargs="+", required=True, help="One or more TML CSV files")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    odds = pd.read_csv(args.odds, low_memory=False)
    tml = pd.concat((pd.read_csv(path, low_memory=False) for path in args.tml), ignore_index=True)
    joined = join_odds_to_tml(odds, tml)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    joined.to_csv(args.output, index=False)
    print(joined["join_status"].value_counts(dropna=False).to_string())
    print(f"Wrote {len(joined)} rows -> {args.output}")


if __name__ == "__main__":
    main()
