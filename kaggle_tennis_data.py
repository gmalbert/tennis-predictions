"""Research utilities for the Kaggle TennisExplorer odds dataset.

The raw CSV is intentionally kept outside version control.  This module
normalises it into leakage-safe research features, profiles market coverage,
and validates the overlapping ATP rows against the project's TML data.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score


RAW_DATASET = Path(
    "data_files/external/tennis-results-and-betting-odds-20142025/"
    "tennis_matches_2014_2025.csv"
)
TML_ODDS = Path("tml-data/atp_2020_2025_with_odds.csv")

MONEYLINE_COLUMNS = [
    "bet365_odds_a", "bet365_odds_b",
    "Betfair_odds_a", "Betfair_odds_b",
    "Ladbrokes_odds_a", "Ladbrokes_odds_b",
    "Unibet_odds_a", "Unibet_odds_b",
    "best_odds_a", "best_odds_b",
]


def normalize_text(value: object) -> str:
    """Return a conservative ASCII key for names and tournaments."""
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(character for character in text if not unicodedata.combining(character))
    return re.sub(r"[^a-z0-9]+", "", text.lower())


def player_source_id(url: object, fallback_name: object) -> str:
    """Use the TennisExplorer player slug as a stable source ID."""
    if isinstance(url, str) and url.strip():
        path = urlparse(url).path.rstrip("/")
        slug = path.rsplit("/", 1)[-1]
        if slug:
            return f"te:{slug.lower()}"
    return f"name:{normalize_text(fallback_name)}"


def match_source_id(url: object) -> str:
    """Extract TennisExplorer's match ID from a match-detail URL."""
    if not isinstance(url, str):
        return ""
    values = parse_qs(urlparse(url).query).get("id", [])
    return f"te:{values[0]}" if values else ""


def infer_tier(tour: object, tournament: object) -> str:
    """Infer the source's coarse event tier from its tournament label."""
    label = str(tournament).lower() if not pd.isna(tournament) else ""
    if "challenger" in label:
        return "challenger"
    if re.search(r"(?:^|\s)itf(?:\s|$)", label):
        return "itf"
    return "main"


def devig_two_way(odds_a: object, odds_b: object) -> float:
    """Return the proportional de-vigged probability of side A."""
    try:
        a = float(odds_a)
        b = float(odds_b)
    except (TypeError, ValueError):
        return math.nan
    if not np.isfinite(a) or not np.isfinite(b) or a <= 1.0 or b <= 1.0:
        return math.nan
    implied_a, implied_b = 1.0 / a, 1.0 / b
    return implied_a / (implied_a + implied_b)


def probability_metrics(y_true: np.ndarray, probability: np.ndarray) -> dict[str, float | int]:
    """Return probability-quality metrics after removing missing values."""
    y = np.asarray(y_true, dtype=float)
    p = np.asarray(probability, dtype=float)
    valid = np.isfinite(y) & np.isfinite(p)
    y, p = y[valid].astype(int), np.clip(p[valid], 1e-7, 1 - 1e-7)
    if len(y) == 0:
        return {"rows": 0, "accuracy": math.nan, "auc": math.nan,
                "brier": math.nan, "log_loss": math.nan}
    return {
        "rows": int(len(y)),
        "accuracy": float(accuracy_score(y, p >= 0.5)),
        "auc": float(roc_auc_score(y, p)) if len(np.unique(y)) == 2 else math.nan,
        "brier": float(brier_score_loss(y, p)),
        "log_loss": float(log_loss(y, p, labels=[0, 1])),
    }


def score_total_games(score: object) -> float:
    """Calculate games from a TML score while ignoring tiebreak points."""
    if not isinstance(score, str) or re.search(r"W/O|RET|DEF|ABN|UNF", score, re.I):
        return math.nan
    sets = re.findall(r"(?<![\d(])(\d{1,2})-(\d{1,2})(?!\d)", score)
    if not sets:
        return math.nan
    return float(sum(int(left) + int(right) for left, right in sets))


def load_source(path: str | Path = RAW_DATASET) -> pd.DataFrame:
    """Load and standardise the public research CSV."""
    frame = pd.read_csv(path, low_memory=False)
    frame.attrs["source_column_count"] = len(frame.columns)
    frame["match_datetime"] = pd.to_datetime(frame["match_date_formatted"], errors="coerce")
    frame["match_day"] = frame["match_datetime"].dt.normalize()
    frame["source_match_id"] = frame["match_link"].map(match_source_id)
    frame["player_a_id"] = [
        player_source_id(url, name)
        for url, name in zip(frame["player_a_url"], frame["player_a"])
    ]
    frame["player_b_id"] = [
        player_source_id(url, name)
        for url, name in zip(frame["player_b_url"], frame["player_b"])
    ]
    frame["tier"] = [
        infer_tier(tour, tournament)
        for tour, tournament in zip(frame["tour"], frame["tournament"])
    ]
    frame["surface_key"] = frame["surface"].astype(str).str.lower().fillna("unknown")
    return frame


def profile_source(frame: pd.DataFrame) -> dict:
    """Profile coverage, identifiers, duplicates, and market availability."""
    odds_columns = [
        column for column in frame.columns
        if "odds" in column.lower() or "handicap" in column.lower()
        or "total_games_line" in column.lower()
    ]
    completed = frame["completed"].eq(1)
    invalid_moneyline = (
        frame[["bet365_odds_a", "bet365_odds_b"]].notna().all(axis=1)
        & ((frame["bet365_odds_a"] <= 1.0) | (frame["bet365_odds_b"] <= 1.0))
    )
    change_mask = frame[["bet365_odds_a", "bet365_odds_a_opening"]].notna().all(axis=1)
    changed = (
        frame.loc[change_mask, "bet365_odds_a"]
        - frame.loc[change_mask, "bet365_odds_a_opening"]
    ).abs().gt(1e-12)
    return {
        "rows": int(len(frame)),
        "columns": int(frame.attrs.get("source_column_count", len(frame.columns))),
        "completed_rows": int(completed.sum()),
        "incomplete_rows": int((~completed).sum()),
        "date_min": frame["match_day"].min().date().isoformat(),
        "date_max": frame["match_day"].max().date().isoformat(),
        "tour_rows": {str(key): int(value) for key, value in frame["tour"].value_counts().items()},
        "tier_rows": {str(key): int(value) for key, value in frame["tier"].value_counts().items()},
        "surface_rows": {
            str(key): int(value) for key, value in frame["surface_key"].value_counts().items()
        },
        "comment_rows": {
            str(key): int(value) for key, value in frame["comment"].value_counts().items()
        },
        "exact_duplicate_rows": int(frame.duplicated().sum()),
        "duplicate_match_ids": int(
            frame.loc[frame["source_match_id"].ne(""), "source_match_id"].duplicated().sum()
        ),
        "duplicate_match_keys": int(
            frame.duplicated(["match_datetime", "player_a_id", "player_b_id", "tournament"]).sum()
        ),
        "missing_match_ids": int(frame["source_match_id"].eq("").sum()),
        "missing_player_ids": int(
            frame["player_a_id"].str.startswith("name:").sum()
            + frame["player_b_id"].str.startswith("name:").sum()
        ),
        "invalid_bet365_moneyline_rows": int(invalid_moneyline.sum()),
        "bet365_open_close_changed_rows": int(changed.sum()),
        "bet365_open_close_comparable_rows": int(change_mask.sum()),
        "coverage": {
            column: float(frame[column].notna().mean()) for column in odds_columns
        },
    }


def _elo_probability(difference: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-difference / 400.0))


def add_leakage_safe_elo(frame: pd.DataFrame, k_factor: float = 32.0) -> pd.DataFrame:
    """Add canonical-orientation pre-match Elo features in chronological order.

    Two histories are maintained: all levels, and main tour only.  This makes
    the lower-tier seeding experiment a direct like-for-like comparison.
    """
    completed = frame[frame["completed"].eq(1) & frame["match_datetime"].notna()].copy()
    completed = completed.sort_values(["match_datetime", "source_match_id"]).reset_index(drop=True)

    all_ratings: dict[tuple[str, str], float] = {}
    all_surface: dict[tuple[str, str, str], float] = {}
    main_ratings: dict[tuple[str, str], float] = {}
    main_surface: dict[tuple[str, str, str], float] = {}
    records: list[dict] = []

    def rating(store: dict, key: tuple) -> float:
        return store.get(key, 1500.0)

    def update(store: dict, winner_key: tuple, loser_key: tuple) -> None:
        winner_rating = rating(store, winner_key)
        loser_rating = rating(store, loser_key)
        expected = _elo_probability(winner_rating - loser_rating)
        delta = k_factor * (1.0 - expected)
        store[winner_key] = winner_rating + delta
        store[loser_key] = loser_rating - delta

    for row in completed.itertuples(index=False):
        tour = str(row.tour)
        surface = str(row.surface_key)
        a_id, b_id = str(row.player_a_id), str(row.player_b_id)
        canonical_a = a_id <= b_id
        first_id, second_id = (a_id, b_id) if canonical_a else (b_id, a_id)
        label = 1 if canonical_a else 0

        all_diff = rating(all_ratings, (tour, first_id)) - rating(all_ratings, (tour, second_id))
        all_surface_diff = (
            rating(all_surface, (tour, surface, first_id))
            - rating(all_surface, (tour, surface, second_id))
        )
        main_diff = rating(main_ratings, (tour, first_id)) - rating(main_ratings, (tour, second_id))
        main_surface_diff = (
            rating(main_surface, (tour, surface, first_id))
            - rating(main_surface, (tour, surface, second_id))
        )

        opening_a = devig_two_way(row.bet365_odds_a_opening, row.bet365_odds_b_opening)
        closing_a = devig_two_way(row.bet365_odds_a, row.bet365_odds_b)
        records.append({
            "source_match_id": row.source_match_id,
            "match_datetime": row.match_datetime,
            "tournament_year": int(row.tournament_year),
            "tour": tour,
            "tier": row.tier,
            "surface_key": surface,
            "match_format": row.match_format,
            "target": label,
            "elo_all_diff": all_diff,
            "surface_elo_all_diff": all_surface_diff,
            "elo_main_diff": main_diff,
            "surface_elo_main_diff": main_surface_diff,
            "bet365_open_probability": opening_a if canonical_a else 1.0 - opening_a,
            "bet365_close_probability": closing_a if canonical_a else 1.0 - closing_a,
        })

        update(all_ratings, (tour, a_id), (tour, b_id))
        update(all_surface, (tour, surface, a_id), (tour, surface, b_id))
        if row.tier == "main":
            update(main_ratings, (tour, a_id), (tour, b_id))
            update(main_surface, (tour, surface, a_id), (tour, surface, b_id))

    return pd.DataFrame.from_records(records)


def _fit_calibrated_logistic(
    frame: pd.DataFrame,
    feature_columns: list[str],
    train_end: int = 2023,
    calibration_year: int = 2024,
    test_year: int = 2025,
) -> tuple[dict, np.ndarray, pd.DataFrame]:
    model_frame = frame.dropna(subset=feature_columns + ["target"]).copy()
    train = model_frame[model_frame["tournament_year"] <= train_end]
    calibration = model_frame[model_frame["tournament_year"].eq(calibration_year)]
    test = model_frame[model_frame["tournament_year"].eq(test_year)].copy()
    if min(len(train), len(calibration), len(test)) == 0:
        return probability_metrics(np.array([]), np.array([])), np.array([]), test

    estimator = LogisticRegression(max_iter=500, random_state=42)
    estimator.fit(train[feature_columns], train["target"])
    calibration_probability = estimator.predict_proba(calibration[feature_columns])[:, 1]
    calibrator = IsotonicRegression(out_of_bounds="clip")
    calibrator.fit(calibration_probability, calibration["target"])
    raw_probability = estimator.predict_proba(test[feature_columns])[:, 1]
    probability = calibrator.predict(raw_probability)
    return probability_metrics(test["target"].to_numpy(), probability), probability, test


def run_model_experiments(features: pd.DataFrame) -> dict:
    """Run chronological ATP/WTA Elo and market experiments."""
    results: dict[str, dict] = {}
    for tour in ("ATP", "WTA"):
        tour_rows = features[features["tour"].eq(tour)]
        main_rows = tour_rows[tour_rows["tier"].eq("main")]
        main_only, _, _ = _fit_calibrated_logistic(
            main_rows, ["elo_main_diff", "surface_elo_main_diff"]
        )
        all_history, _, _ = _fit_calibrated_logistic(
            main_rows, ["elo_all_diff", "surface_elo_all_diff"]
        )
        all_tiers, _, all_tiers_test = _fit_calibrated_logistic(
            tour_rows, ["elo_all_diff", "surface_elo_all_diff"]
        )
        elo_plus_open, _, _ = _fit_calibrated_logistic(
            tour_rows,
            ["elo_all_diff", "surface_elo_all_diff", "bet365_open_probability"],
        )
        market_test = all_tiers_test
        results[tour] = {
            "main_tour_2025_main_history_elo": main_only,
            "main_tour_2025_all_history_elo": all_history,
            "all_tiers_2025_all_history_elo": all_tiers,
            "all_tiers_2025_elo_plus_bet365_open": elo_plus_open,
            "all_tiers_2025_bet365_open": probability_metrics(
                market_test["target"].to_numpy(),
                market_test["bet365_open_probability"].to_numpy(),
            ),
            "all_tiers_2025_bet365_close": probability_metrics(
                market_test["target"].to_numpy(),
                market_test["bet365_close_probability"].to_numpy(),
            ),
        }
    return results


def run_secondary_market_experiments(
    frame: pd.DataFrame,
    features: pd.DataFrame,
    year: int = 2025,
) -> dict:
    """Evaluate and model Bet365 handicap and total-game markets.

    Handicap sides are placed in a canonical pre-match player orientation so
    that the dataset's winner-first storage cannot leak the match outcome.
    """
    research = frame[frame["completed"].eq(1)].merge(
        features[[
            "source_match_id", "elo_all_diff", "surface_elo_all_diff",
            "tournament_year", "tour", "surface_key", "match_format",
        ]],
        on="source_match_id",
        how="inner",
        suffixes=("", "_feature"),
    )
    research["tournament_year"] = research["tournament_year_feature"]
    research["canonical_a"] = research["player_a_id"] <= research["player_b_id"]

    handicap_probability_a = np.array([
        devig_two_way(a, b)
        for a, b in zip(research["bet365_odds_handicap_a"], research["bet365_odds_handicap_b"])
    ])
    handicap_open_probability_a = np.array([
        devig_two_way(a, b)
        for a, b in zip(
            research["bet365_odds_handicap_a_opening"],
            research["bet365_odds_handicap_b_opening"],
        )
    ])
    canonical_a = research["canonical_a"].to_numpy(dtype=bool)
    research["handicap_probability"] = np.where(
        canonical_a, handicap_probability_a, 1.0 - handicap_probability_a
    )
    research["handicap_open_probability"] = np.where(
        canonical_a, handicap_open_probability_a, 1.0 - handicap_open_probability_a
    )
    research["canonical_handicap_line"] = np.where(
        canonical_a, research["bet365_handicap"], -research["bet365_handicap"]
    )
    canonical_games = np.where(canonical_a, research["total_games_a"], research["total_games_b"])
    opponent_games = np.where(canonical_a, research["total_games_b"], research["total_games_a"])
    handicap_margin = canonical_games + research["canonical_handicap_line"] - opponent_games
    research["handicap_target"] = np.where(
        handicap_margin > 0, 1.0, np.where(handicap_margin < 0, 0.0, np.nan)
    )

    research["over_probability"] = [
        devig_two_way(over, under)
        for over, under in zip(research["bet365_odds_over"], research["bet365_odds_under"])
    ]
    research["over_open_probability"] = [
        devig_two_way(over, under)
        for over, under in zip(
            research["bet365_odds_over_opening"], research["bet365_odds_under_opening"]
        )
    ]
    total_margin = research["total_games"] - research["bet365_total_games_line"]
    research["over_target"] = np.where(
        total_margin > 0, 1.0, np.where(total_margin < 0, 0.0, np.nan)
    )
    research["abs_elo_diff"] = research["elo_all_diff"].abs()
    research["abs_surface_elo_diff"] = research["surface_elo_all_diff"].abs()
    research["is_wta"] = research["tour_feature"].eq("WTA").astype(int)
    for surface in ("clay", "grass", "indoors"):
        research[f"surface_{surface}"] = research["surface_key_feature"].eq(surface).astype(int)

    handicap_model, _, _ = _fit_calibrated_logistic(
        research.rename(columns={"handicap_target": "target"}),
        [
            "elo_all_diff", "surface_elo_all_diff", "canonical_handicap_line",
            "handicap_open_probability", "match_format_feature", "is_wta",
            "surface_clay", "surface_grass", "surface_indoors",
        ],
    )
    total_model, _, _ = _fit_calibrated_logistic(
        research.rename(columns={"over_target": "target"}),
        [
            "abs_elo_diff", "abs_surface_elo_diff", "bet365_total_games_line",
            "over_open_probability", "match_format_feature", "is_wta",
            "surface_clay", "surface_grass", "surface_indoors",
        ],
    )

    test = research[research["tournament_year"].eq(year)]

    return {
        "bet365_handicap_open": probability_metrics(
            test["handicap_target"], test["handicap_open_probability"]
        ),
        "bet365_handicap_close": probability_metrics(
            test["handicap_target"], test["handicap_probability"]
        ),
        "handicap_elo_plus_open_model": handicap_model,
        "bet365_total_open": probability_metrics(
            test["over_target"], test["over_open_probability"]
        ),
        "bet365_total_close": probability_metrics(
            test["over_target"], test["over_probability"]
        ),
        "total_elo_plus_open_model": total_model,
    }


def validate_tml_overlap(source: pd.DataFrame, tml_path: str | Path = TML_ODDS) -> dict:
    """Greedily match ATP TML rows to source rows and compare dates, scores, and odds."""
    tml = pd.read_csv(tml_path, low_memory=False)
    tml["tourney_day"] = pd.to_datetime(
        tml["tourney_date"].astype(str), format="%Y%m%d", errors="coerce"
    )
    tml["winner_key"] = tml["winner_name"].map(normalize_text)
    tml["loser_key"] = tml["loser_name"].map(normalize_text)
    tml["pair_key"] = tml["winner_key"] + "|" + tml["loser_key"]
    tml["tournament_key"] = tml["tourney_name"].map(normalize_text)
    tml["score_total_games"] = tml["score"].map(score_total_games)
    tml_rows_by_year = {
        str(int(key)): int(value)
        for key, value in tml["tourney_day"].dt.year.value_counts().sort_index().items()
    }

    candidates = source[
        source["completed"].eq(1) & source["tour"].eq("ATP")
    ].copy()
    candidates["winner_key"] = candidates["player_a"].map(normalize_text)
    candidates["loser_key"] = candidates["player_b"].map(normalize_text)
    candidates["pair_key"] = candidates["winner_key"] + "|" + candidates["loser_key"]
    candidates["tournament_key"] = candidates["tournament"].map(normalize_text)
    candidate_groups = {
        key: group.copy() for key, group in candidates.groupby("pair_key", sort=False)
    }

    used_ids: set[str] = set()
    matches: list[dict] = []
    for row in tml.sort_values("tourney_day").itertuples(index=False):
        group = candidate_groups.get(row.pair_key)
        if group is None or pd.isna(row.tourney_day):
            continue
        delta = (group["match_day"] - row.tourney_day).dt.days
        eligible = group[delta.between(-3, 21) & ~group["source_match_id"].isin(used_ids)].copy()
        if eligible.empty:
            continue
        eligible["date_delta"] = (eligible["match_day"] - row.tourney_day).dt.days
        eligible["tournament_similarity"] = eligible["tournament_key"].map(
            lambda value: SequenceMatcher(None, row.tournament_key, value).ratio()
        )
        tml_surface = str(row.surface).lower()
        eligible["surface_match"] = eligible["surface_key"].map(
            lambda value: value == tml_surface or (value == "indoors" and tml_surface == "hard")
        )
        eligible["match_cost"] = (
            eligible["date_delta"].abs()
            + (1.0 - eligible["tournament_similarity"]) * 8.0
            + (~eligible["surface_match"]).astype(float) * 12.0
        )
        selected = eligible.sort_values(["match_cost", "date_delta"]).iloc[0]
        used_ids.add(selected["source_match_id"])
        matches.append({
            "tml_year": int(row.tourney_day.year),
            "tml_level": str(row.tourney_level),
            "date_delta": int(selected["date_delta"]),
            "tournament_similarity": float(selected["tournament_similarity"]),
            "surface_match": bool(selected["surface_match"]),
            "score_games_match": (
                bool(float(row.score_total_games) == float(selected["total_games"]))
                if pd.notna(row.score_total_games) and pd.notna(selected["total_games"])
                else None
            ),
            "tml_b365_w": row.B365W,
            "tml_b365_l": row.B365L,
            "source_b365_w": selected["bet365_odds_a"],
            "source_b365_l": selected["bet365_odds_b"],
        })

    matched = pd.DataFrame(matches)
    if matched.empty:
        return {"tml_rows": int(len(tml)), "matched_rows": 0, "match_rate": 0.0}
    score_comparable = matched["score_games_match"].notna()
    odds_comparable = matched[
        ["tml_b365_w", "tml_b365_l", "source_b365_w", "source_b365_l"]
    ].notna().all(axis=1)
    odds_difference = pd.concat([
        (matched.loc[odds_comparable, "tml_b365_w"] - matched.loc[odds_comparable, "source_b365_w"]).abs(),
        (matched.loc[odds_comparable, "tml_b365_l"] - matched.loc[odds_comparable, "source_b365_l"]).abs(),
    ])
    return {
        "tml_rows": int(len(tml)),
        "matched_rows": int(len(matched)),
        "match_rate": float(len(matched) / len(tml)),
        "surface_match_rate": float(matched["surface_match"].mean()),
        "score_comparable_rows": int(score_comparable.sum()),
        "score_games_match_rate": float(
            matched.loc[score_comparable, "score_games_match"].astype(bool).mean()
        ),
        "date_delta_days": {
            "median": float(matched["date_delta"].median()),
            "p95": float(matched["date_delta"].quantile(0.95)),
            "max": int(matched["date_delta"].max()),
        },
        "odds_comparable_rows": int(odds_comparable.sum()),
        "bet365_absolute_difference": {
            "median": float(odds_difference.median()) if len(odds_difference) else math.nan,
            "p95": float(odds_difference.quantile(0.95)) if len(odds_difference) else math.nan,
        },
        "matched_rows_by_year": {
            str(int(key)): int(value) for key, value in matched["tml_year"].value_counts().sort_index().items()
        },
        "tml_rows_by_year": tml_rows_by_year,
        "match_rate_by_year": {
            year: float(
                int(matched["tml_year"].eq(int(year)).sum()) / row_count
            )
            for year, row_count in tml_rows_by_year.items()
        },
        "matched_rows_by_level": {
            str(key): int(value) for key, value in matched["tml_level"].value_counts().items()
        },
    }
