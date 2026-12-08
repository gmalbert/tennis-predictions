"""Production integration for the TennisExplorer/Kaggle historical dataset.

The raw file is winner-first and mixes opening and closing prices in wide
columns.  This module converts it into explicit, reviewable contracts:

* canonical matches in source-player order;
* source-to-TML player aliases;
* one row per bookmaker, market, and price stage;
* bounded, one-to-one links from TML matches to actual match timestamps; and
* a compact opening-moneyline overlay for the production feature pipeline.

Closing prices are retained for evaluation, but are never marked usable as a
pre-match feature.  Handicap and total opening odds are also research-only
because the source does not provide the corresponding opening line.
"""

from __future__ import annotations

import json
import math
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from kaggle_tennis_data import normalize_text, score_total_games
from tennis_analytics.data_contract import normalize_alias, normalize_match_status


MATCH_COLUMNS = [
    "match_id", "source_match_id", "actual_match_at", "match_day", "tour",
    "tournament", "tournament_key", "tournament_year", "tier", "round",
    "surface", "indoor", "best_of", "status", "completed",
    "player_1_id", "player_1_name", "player_2_id", "player_2_name",
    "player_1_canonical_id", "player_2_canonical_id", "winner_side",
    "total_games", "total_sets_winner", "total_sets_loser",
]


def _clean_id(value: object) -> str | None:
    if pd.isna(value):
        return None
    text = str(value).strip()
    if not text or text.casefold() in {"nan", "none"}:
        return None
    return re.sub(r"\.0$", "", text)


def _surface_contract(value: object) -> tuple[str, bool]:
    text = str(value or "").strip().casefold()
    if text == "indoors":
        return "Hard", True
    mapping = {"hard": "Hard", "clay": "Clay", "grass": "Grass", "carpet": "Carpet"}
    return mapping.get(text, "Unknown"), False


def _surname_initial_key(value: object) -> str | None:
    """Return a conservative surname + first-initial identity block."""
    key = normalize_alias(value)
    tokens = key.split()
    if len(tokens) < 2:
        return None
    return f"{tokens[-1]}_{tokens[0][0]}"


def build_player_aliases(source: pd.DataFrame, tml: pd.DataFrame) -> pd.DataFrame:
    """Resolve exact normalized source names to unique TML player IDs.

    Unresolved and ambiguous names remain in the table with ``pending`` status
    so that manual improvements never silently change historical identities.
    """
    tml_players = []
    for side in ("winner", "loser"):
        if f"{side}_name" not in tml or f"{side}_id" not in tml:
            continue
        part = tml[[f"{side}_name", f"{side}_id"]].copy()
        part.columns = ["tml_name", "tml_player_id"]
        tml_players.append(part)
    all_tml = pd.concat(tml_players, ignore_index=True).dropna()
    all_tml["tml_player_id"] = all_tml["tml_player_id"].map(_clean_id)
    all_tml["alias_key"] = all_tml["tml_name"].map(normalize_alias)
    all_tml["surname_initial_key"] = all_tml["tml_name"].map(_surname_initial_key)
    all_tml = all_tml.dropna(subset=["tml_player_id"]).drop_duplicates()
    tml_lookup = (
        all_tml.groupby("alias_key")["tml_player_id"]
        .agg(lambda values: sorted(set(values)))
        .to_dict()
    )
    tml_names = (
        all_tml.drop_duplicates("tml_player_id")
        .set_index("tml_player_id")["tml_name"]
        .to_dict()
    )
    tml_block_lookup = (
        all_tml.dropna(subset=["surname_initial_key"])
        .groupby("surname_initial_key")["tml_player_id"]
        .agg(lambda values: sorted(set(values)))
        .to_dict()
    )

    source_players = []
    for side in ("a", "b"):
        part = source[[f"player_{side}_id", f"player_{side}", "tour"]].copy()
        part.columns = ["source_player_id", "alias", "tour"]
        source_players.append(part)
    players = pd.concat(source_players, ignore_index=True).drop_duplicates()
    players["alias_key"] = players["alias"].map(normalize_alias)
    players["surname_initial_key"] = players["alias"].map(_surname_initial_key)
    source_block_counts = players.groupby("surname_initial_key", dropna=True)[
        "source_player_id"
    ].nunique()

    rows: list[dict[str, Any]] = []
    for row in players.itertuples(index=False):
        candidates = tml_lookup.get(row.alias_key, [])
        match_method = "exact_normalized_name" if len(candidates) == 1 else None
        if (
            len(candidates) == 0
            and row.surname_initial_key
            and source_block_counts.get(row.surname_initial_key, 0) == 1
        ):
            blocked = tml_block_lookup.get(row.surname_initial_key, [])
            if len(blocked) == 1:
                candidates = blocked
                match_method = "unique_surname_initial"
        resolution = "resolved" if len(candidates) == 1 else (
            "ambiguous" if len(candidates) > 1 else "unresolved"
        )
        tml_id = candidates[0] if len(candidates) == 1 else None
        canonical_id = f"tml:{tml_id}" if tml_id else str(row.source_player_id)
        rows.append({
            "canonical_player_id": canonical_id,
            "alias": str(row.alias),
            "alias_key": row.alias_key,
            "source": "tennisexplorer",
            "source_player_id": str(row.source_player_id),
            "tour": str(row.tour),
            "tml_player_id": tml_id,
            "tml_name": tml_names.get(tml_id),
            "resolution": resolution,
            "match_method": match_method,
            "status": "approved" if resolution == "resolved" else "pending",
            "reviewed_at": None,
        })
    aliases = pd.DataFrame(rows).sort_values(
        ["resolution", "alias_key", "source_player_id"]
    ).reset_index(drop=True)

    # One source URL slug should not be auto-approved to multiple TML IDs.
    resolved_counts = (
        aliases[aliases["resolution"].eq("resolved")]
        .groupby("source_player_id")["tml_player_id"].nunique()
    )
    conflicts = set(resolved_counts[resolved_counts > 1].index)
    if conflicts:
        mask = aliases["source_player_id"].isin(conflicts)
        aliases.loc[mask, ["tml_player_id", "tml_name"]] = None
        aliases.loc[mask, "canonical_player_id"] = aliases.loc[mask, "source_player_id"]
        aliases.loc[mask, "resolution"] = "conflict"
        aliases.loc[mask, "status"] = "pending"
    return aliases


def _alias_maps(aliases: pd.DataFrame) -> tuple[dict[str, str], dict[str, str]]:
    resolved = aliases[
        aliases["resolution"].eq("resolved") & aliases["tml_player_id"].notna()
    ].drop_duplicates("source_player_id")
    tml = dict(zip(resolved["source_player_id"], resolved["tml_player_id"]))
    canonical = (
        aliases.sort_values("status")
        .drop_duplicates("source_player_id")
        .set_index("source_player_id")["canonical_player_id"]
        .to_dict()
    )
    return tml, canonical


def build_canonical_matches(source: pd.DataFrame, aliases: pd.DataFrame) -> pd.DataFrame:
    """Convert winner-first source rows to deterministic player-1/player-2 rows."""
    _, canonical_map = _alias_maps(aliases)
    a_id = source["player_a_id"].astype(str)
    b_id = source["player_b_id"].astype(str)
    a_first = a_id.le(b_id)
    completed = source["completed"].eq(1)
    surface_key = source["surface"].astype(str).str.strip().str.casefold()
    surface = surface_key.map({
        "hard": "Hard", "indoors": "Hard", "clay": "Clay",
        "grass": "Grass", "carpet": "Carpet",
    }).fillna("Unknown")
    status = source.get("comment", pd.Series(index=source.index, dtype=object)).map(
        normalize_match_status
    )
    status = status.mask(completed & status.eq("unknown"), "completed")
    p1_id = pd.Series(np.where(a_first, a_id, b_id), index=source.index)
    p2_id = pd.Series(np.where(a_first, b_id, a_id), index=source.index)
    out = pd.DataFrame({
        "match_id": source["source_match_id"].astype(str),
        "source_match_id": source["source_match_id"].astype(str),
        "actual_match_at": source["match_datetime"],
        "match_day": source["match_day"],
        "tour": source["tour"].astype(str).str.upper(),
        "tournament": source["tournament"].astype(str),
        "tournament_key": source["tournament"].map(normalize_text),
        "tournament_year": pd.to_numeric(source["tournament_year"], errors="coerce").astype("Int64"),
        "tier": source["tier"].astype(str),
        "round": source.get("round"),
        "surface": surface,
        "indoor": surface_key.eq("indoors"),
        "best_of": pd.to_numeric(source["match_format"], errors="coerce").astype("Int64"),
        "status": status,
        "completed": completed,
        "player_1_id": p1_id,
        "player_1_name": np.where(a_first, source["player_a"].astype(str), source["player_b"].astype(str)),
        "player_2_id": p2_id,
        "player_2_name": np.where(a_first, source["player_b"].astype(str), source["player_a"].astype(str)),
        "player_1_canonical_id": p1_id.map(canonical_map).fillna(p1_id),
        "player_2_canonical_id": p2_id.map(canonical_map).fillna(p2_id),
        "winner_side": pd.Series(
            np.where(completed, np.where(a_first, 1, 2), np.nan), index=source.index
        ).astype("Int64"),
        "total_games": source.get("total_games"),
        "total_sets_winner": source.get("total_sets_a"),
        "total_sets_loser": source.get("total_sets_b"),
    })
    # Three source rows contain neither player URL nor a usable fallback name,
    # producing the same ``name:`` identity on both sides.  They cannot form a
    # valid singles match and are deliberately quarantined from derived tables.
    valid_identity = out["source_match_id"].ne("") & out["player_1_id"].ne(out["player_2_id"])
    return out.loc[valid_identity, MATCH_COLUMNS].reset_index(drop=True)


def _price_specifications() -> list[dict[str, Any]]:
    specs: list[dict[str, Any]] = []
    books = {
        "bet365": "bet365",
        "betfair": "Betfair",
        "ladbrokes": "Ladbrokes",
        "unibet": "Unibet",
    }
    for bookmaker, prefix in books.items():
        for stage, suffix in (("opening", "_opening"), ("closing", "")):
            specs.append({
                "bookmaker": bookmaker, "market": "moneyline", "stage": stage,
                "odds_a": f"{prefix}_odds_a{suffix}",
                "odds_b": f"{prefix}_odds_b{suffix}", "line": None,
                "reference_line": None,
            })
    for bookmaker, prefix in {"bet365": "bet365", "ladbrokes": "Ladbrokes", "unibet": "Unibet"}.items():
        for market, odds_left, odds_right, line_col in (
            ("handicap_games", "odds_handicap_a", "odds_handicap_b", "handicap"),
            ("total_games", "odds_over", "odds_under", "total_games_line"),
        ):
            for stage, suffix in (("opening", "_opening"), ("closing", "")):
                specs.append({
                    "bookmaker": bookmaker, "market": market, "stage": stage,
                    "odds_a": f"{prefix}_{odds_left}{suffix}",
                    "odds_b": f"{prefix}_{odds_right}{suffix}",
                    # Opening handicap/total lines are absent from the source.
                    "line": f"{prefix}_{line_col}" if stage == "closing" else None,
                    # Preserve the source's single line for research without
                    # representing it as the true opening line.
                    "reference_line": f"{prefix}_{line_col}",
                })
    return specs


def build_price_observations(source: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Return valid two-way prices in bookmaker/market/stage long form."""
    match_contract = matches[[
        "source_match_id", "actual_match_at", "player_1_id", "player_2_id",
    ]].copy()
    base = source.merge(match_contract, on="source_match_id", how="inner", validate="one_to_one")
    base["source_a_is_player_1"] = base["player_a_id"].astype(str).eq(base["player_1_id"])
    chunks: list[pd.DataFrame] = []
    for spec in _price_specifications():
        if spec["odds_a"] not in base or spec["odds_b"] not in base:
            continue
        odds_a = pd.to_numeric(base[spec["odds_a"]], errors="coerce")
        odds_b = pd.to_numeric(base[spec["odds_b"]], errors="coerce")
        valid = odds_a.gt(1.0) & odds_b.gt(1.0) & np.isfinite(odds_a) & np.isfinite(odds_b)
        if not valid.any():
            continue
        part = base.loc[valid, [
            "source_match_id", "actual_match_at", "player_1_id", "player_2_id",
            "source_a_is_player_1",
        ]].copy()
        a_first = part["source_a_is_player_1"].to_numpy(dtype=bool)
        part["bookmaker"] = spec["bookmaker"]
        part["market"] = spec["market"]
        part["price_stage"] = spec["stage"]
        part["player_1_odds"] = np.where(a_first, odds_a[valid], odds_b[valid])
        part["player_2_odds"] = np.where(a_first, odds_b[valid], odds_a[valid])
        if spec["line"] and spec["line"] in base:
            raw_line = pd.to_numeric(base.loc[valid, spec["line"]], errors="coerce")
            if spec["market"] == "handicap_games":
                part["line_player_1"] = np.where(a_first, raw_line, -raw_line)
            else:
                part["line_player_1"] = raw_line.to_numpy()
        else:
            part["line_player_1"] = np.nan
        part["line_available"] = part["line_player_1"].notna()
        if spec["reference_line"] and spec["reference_line"] in base:
            raw_reference = pd.to_numeric(
                base.loc[valid, spec["reference_line"]], errors="coerce"
            )
            if spec["market"] == "handicap_games":
                part["reference_line_player_1"] = np.where(
                    a_first, raw_reference, -raw_reference
                )
            else:
                part["reference_line_player_1"] = raw_reference.to_numpy()
        else:
            part["reference_line_player_1"] = np.nan
        part["reference_line_available"] = part["reference_line_player_1"].notna()
        part["line_semantics"] = np.where(
            part["line_available"],
            "same_stage_line",
            np.where(part["reference_line_available"], "unverified_source_line", "none"),
        )
        part["observed_at"] = pd.NaT
        part["time_semantics"] = "stage_only_no_timestamp"
        part["usable_pre_match"] = (
            part["price_stage"].eq("opening")
            & (part["market"].eq("moneyline") | part["line_available"])
        )
        part["usable_research"] = (
            part["market"].eq("moneyline") | part["reference_line_available"]
        )
        chunks.append(part.drop(columns="source_a_is_player_1"))
    if not chunks:
        return pd.DataFrame()
    return pd.concat(chunks, ignore_index=True).sort_values(
        ["source_match_id", "bookmaker", "market", "price_stage"]
    ).reset_index(drop=True)


def link_matches_to_tml(
    source: pd.DataFrame,
    aliases: pd.DataFrame,
    tml: pd.DataFrame,
    minimum_day_delta: int = -3,
    maximum_day_delta: int = 21,
) -> pd.DataFrame:
    """Link TML rows to source rows using IDs plus event context.

    Candidate generation and scoring are vectorized.  A final deterministic
    greedy pass over candidates ordered by cost enforces a one-to-one mapping.
    """
    tml_id_map, _ = _alias_maps(aliases)
    candidates = source[source["completed"].eq(1)].copy()
    candidates["source_winner_id"] = candidates["player_a_id"].map(tml_id_map)
    candidates["source_loser_id"] = candidates["player_b_id"].map(tml_id_map)
    candidates = candidates.dropna(subset=["source_winner_id", "source_loser_id", "match_day"])
    candidates["pair_key"] = candidates.apply(
        lambda row: "|".join(sorted([row.source_winner_id, row.source_loser_id])), axis=1
    )
    candidates["source_tournament_key"] = candidates["tournament"].map(normalize_text)
    candidates = candidates[[
        "source_match_id", "match_datetime", "match_day", "surface_key",
        "source_winner_id", "source_loser_id", "pair_key",
        "source_tournament_key", "total_games",
    ]]

    working = tml.copy()
    working["tml_row_id"] = np.arange(len(working), dtype=np.int64)
    working["tml_match_day"] = pd.to_datetime(
        working["tourney_date"].astype(str), format="%Y%m%d", errors="coerce"
    )
    working["tml_winner_id"] = working["winner_id"].map(_clean_id)
    working["tml_loser_id"] = working["loser_id"].map(_clean_id)
    working["pair_key"] = working.apply(
        lambda row: "|".join(sorted([row.tml_winner_id, row.tml_loser_id]))
        if row.tml_winner_id and row.tml_loser_id else None,
        axis=1,
    )
    working["tml_tournament_key"] = working["tourney_name"].map(normalize_text)
    working = working.dropna(subset=["pair_key", "tml_match_day"])[[
        "tml_row_id", "tourney_id", "match_num", "tml_match_day", "tourney_name",
        "surface", "tml_winner_id", "tml_loser_id", "pair_key",
        "tml_tournament_key", "score",
    ]]

    eligible = working.merge(candidates, on="pair_key", how="inner", validate="many_to_many")
    eligible["date_delta_days"] = (eligible["match_day"] - eligible["tml_match_day"]).dt.days
    eligible = eligible[
        eligible["date_delta_days"].between(minimum_day_delta, maximum_day_delta)
    ].copy()
    eligible["tournament_similarity"] = [
        SequenceMatcher(None, left, right).ratio()
        for left, right in zip(eligible["tml_tournament_key"], eligible["source_tournament_key"])
    ]
    tml_surface = eligible["surface"].astype(str).str.casefold()
    source_surface = eligible["surface_key"].astype(str).str.casefold()
    eligible["surface_match"] = source_surface.eq(tml_surface) | (
        source_surface.eq("indoors") & tml_surface.eq("hard")
    )
    eligible["winner_alignment"] = (
        eligible["source_winner_id"].eq(eligible["tml_winner_id"])
        & eligible["source_loser_id"].eq(eligible["tml_loser_id"])
    )
    eligible["match_cost"] = (
        eligible["date_delta_days"].abs()
        + (1.0 - eligible["tournament_similarity"]) * 8.0
        + (~eligible["surface_match"]).astype(float) * 12.0
        + (~eligible["winner_alignment"]).astype(float) * 20.0
    )
    eligible = eligible.sort_values(
        ["match_cost", "date_delta_days", "tml_row_id", "source_match_id"]
    )
    used_tml: set[int] = set()
    used_source: set[str] = set()
    selected_indices: list[int] = []
    for candidate in eligible.itertuples():
        source_id = str(candidate.source_match_id)
        if candidate.tml_row_id in used_tml or source_id in used_source:
            continue
        used_tml.add(candidate.tml_row_id)
        used_source.add(source_id)
        selected_indices.append(candidate.Index)
    selected = eligible.loc[selected_indices].copy()
    selected["score_games_tml"] = selected["score"].map(score_total_games)
    selected["source_games"] = pd.to_numeric(selected["total_games"], errors="coerce")
    comparable = selected["source_games"].notna() & selected["score_games_tml"].notna()
    selected["score_games_match"] = pd.Series(pd.NA, index=selected.index, dtype="boolean")
    selected.loc[comparable, "score_games_match"] = (
        selected.loc[comparable, "source_games"]
        .eq(selected.loc[comparable, "score_games_tml"])
    )
    score_not_false = selected["score_games_match"].isna() | selected["score_games_match"]
    high = (
        selected["winner_alignment"] & selected["surface_match"]
        & selected["tournament_similarity"].ge(0.45) & score_not_false
    )
    medium = selected["winner_alignment"] & selected["surface_match"]
    selected["link_confidence"] = np.where(high, "high", np.where(medium, "medium", "low"))
    links = selected.rename(columns={
        "tourney_id": "tml_tourney_id",
        "match_num": "tml_match_num",
        "tourney_name": "tml_tourney_name",
        "match_datetime": "actual_match_at",
    })[[
        "tml_row_id", "tml_tourney_id", "tml_match_num", "tml_match_day", "tml_tourney_name",
        "tml_winner_id", "tml_loser_id", "source_match_id", "actual_match_at",
        "date_delta_days", "tournament_similarity", "surface_match",
        "winner_alignment", "score_games_match", "match_cost", "link_confidence",
    ]].rename(columns={"tml_match_day": "tml_tourney_date"})
    return links.sort_values(
        ["tml_tourney_date", "tml_tourney_id", "tml_match_num"]
    ).reset_index(drop=True)


def build_opening_odds_overlay(source: pd.DataFrame, links: pd.DataFrame) -> pd.DataFrame:
    """Build winner/loser Bet365 opening prices keyed to TML match identity."""
    source_prices = source[[
        "source_match_id", "bet365_odds_a_opening", "bet365_odds_b_opening"
    ]].copy()
    source_prices.columns = ["source_match_id", "B365W_open", "B365L_open"]
    overlay = links[
        links["winner_alignment"] & links["link_confidence"].isin(["high", "medium"])
    ].merge(source_prices, on="source_match_id", how="left", validate="one_to_one")
    overlay["B365W_open"] = pd.to_numeric(overlay["B365W_open"], errors="coerce")
    overlay["B365L_open"] = pd.to_numeric(overlay["B365L_open"], errors="coerce")
    overlay = overlay[overlay["B365W_open"].gt(1.0) & overlay["B365L_open"].gt(1.0)].copy()
    overlay["market_odds_stage"] = "opening"
    overlay["market_odds_source"] = "kaggle_tennisexplorer_bet365"
    keep = [
        "tml_tourney_id", "tml_match_num", "tml_winner_id", "tml_loser_id",
        "source_match_id", "actual_match_at",
        "B365W_open", "B365L_open", "market_odds_stage", "market_odds_source",
        "link_confidence", "date_delta_days", "tournament_similarity",
    ]
    return overlay[keep].drop_duplicates(
        ["tml_tourney_id", "tml_winner_id", "tml_loser_id"]
    ).reset_index(drop=True)


def validate_integration(
    matches: pd.DataFrame,
    aliases: pd.DataFrame,
    prices: pd.DataFrame,
    links: pd.DataFrame,
    overlay: pd.DataFrame,
) -> dict[str, Any]:
    """Validate invariants and return a compact integration report."""
    problems: list[str] = []
    if matches["source_match_id"].eq("").any() or matches["source_match_id"].duplicated().any():
        problems.append("source match IDs must be non-empty and unique")
    if matches["player_1_id"].eq(matches["player_2_id"]).any():
        problems.append("canonical match sides must differ")
    if not prices.empty:
        if (prices[["player_1_odds", "player_2_odds"]].le(1.0)).any().any():
            problems.append("price table contains invalid decimal odds")
        unsafe = prices["usable_pre_match"] & prices["price_stage"].ne("opening")
        if unsafe.any():
            problems.append("closing prices were marked usable pre-match")
        missing_line = (
            prices["usable_pre_match"] & prices["market"].ne("moneyline")
            & ~prices["line_available"]
        )
        if missing_line.any():
            problems.append("a spread/total without its line was marked usable pre-match")
    if not links.empty:
        if links["tml_row_id"].duplicated().any():
            problems.append("TML links must be one-to-one")
        if links["source_match_id"].duplicated().any():
            problems.append("source links must be one-to-one")
    if not overlay.empty:
        if overlay["market_odds_stage"].ne("opening").any():
            problems.append("feature overlay contains a non-opening price")
        if overlay[["B365W_open", "B365L_open"]].le(1.0).any().any():
            problems.append("feature overlay contains invalid odds")
    if problems:
        raise ValueError("; ".join(problems))

    return {
        "matches": int(len(matches)),
        "completed_matches": int(matches["completed"].sum()),
        "aliases": int(len(aliases)),
        "resolved_aliases": int(aliases["resolution"].eq("resolved").sum()),
        "ambiguous_aliases": int(aliases["resolution"].isin(["ambiguous", "conflict"]).sum()),
        "price_observations": int(len(prices)),
        "pre_match_usable_prices": int(prices["usable_pre_match"].sum()) if not prices.empty else 0,
        "research_usable_prices": int(prices["usable_research"].sum()) if not prices.empty else 0,
        "opening_secondary_reference_line_rows": int((
            prices["price_stage"].eq("opening")
            & prices["market"].isin(["handicap_games", "total_games"])
            & prices["reference_line_available"]
        ).sum()) if not prices.empty else 0,
        "tml_links": int(len(links)),
        "high_confidence_tml_links": int(links["link_confidence"].eq("high").sum()) if not links.empty else 0,
        "opening_odds_overlay_rows": int(len(overlay)),
        "closing_prices_allowed_as_features": False,
        "opening_spread_total_lines_available": False,
    }


def write_integration_outputs(
    matches: pd.DataFrame,
    aliases: pd.DataFrame,
    prices: pd.DataFrame,
    links: pd.DataFrame,
    overlay: pd.DataFrame,
    output_dir: str | Path,
    overlay_path: str | Path,
) -> dict[str, Any]:
    """Validate and write compressed Parquet contracts plus audit JSON."""
    report = validate_integration(matches, aliases, prices, links, overlay)
    target = Path(output_dir)
    target.mkdir(parents=True, exist_ok=True)
    matches.to_parquet(target / "matches.parquet", index=False, compression="zstd")
    aliases.to_parquet(target / "player_aliases.parquet", index=False, compression="zstd")
    aliases.to_csv(target / "player_aliases.csv", index=False)
    prices.to_parquet(target / "prices.parquet", index=False, compression="zstd")
    links.to_parquet(target / "tml_links.parquet", index=False, compression="zstd")
    overlay_target = Path(overlay_path)
    overlay_target.parent.mkdir(parents=True, exist_ok=True)
    overlay.to_parquet(overlay_target, index=False, compression="zstd")
    (target / "integration_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    return report
