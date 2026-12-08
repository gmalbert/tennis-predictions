"""
compute_backlog.py
------------------
Pre-compute model probabilities for all historical matches and save to
data_files/prediction_backlog.parquet.

Run by the daily GitHub Action after features.py and train.py so the
Prediction Backlog tab loads instantly without running inference on-demand.

Reads:   data_files/features_2020_present.parquet
         data_files/tennis_predictor.pkl
Writes:  data_files/prediction_backlog.parquet

Usage:
    python compute_backlog.py               # score last 90 days (default)
    python compute_backlog.py --days 180    # last 180 days
    python compute_backlog.py --all         # score every match (slow)
"""

import argparse
import os
import hashlib

import numpy as np
import pandas as pd

DATA_DIR      = "data_files"
FEATURES_FILE = os.path.join(DATA_DIR, "features_2020_present.parquet")
MODEL_FILE    = os.path.join(DATA_DIR, "tennis_predictor.pkl")
OUTPUT_FILE   = os.path.join(DATA_DIR, "prediction_backlog.parquet")

# Columns to keep in the backlog (keeps the file lean)
KEEP_COLS = [
    "tourney_date", "tourney_name", "surface", "tourney_level", "round",
    "winner_name", "loser_name",
    "winner_rank", "loser_rank",
    "elo_pre_w", "elo_pre_l",
    "mkt_prob_w",
    "model_prob_w",     # filled by this script
    # Canonical target + audit contract
    "match_id", "player_a_id", "player_a_name", "player_b_id", "player_b_name",
    "model_probability_a", "actual_a", "prediction_time", "forecast_for",
    "model_version", "pre_match_frozen", "market_probability_a",
    "selection_odds_a", "closing_odds_a", "observed_at",
]


def main(days: int | None = 90) -> None:
    print(f"[backlog] Loading features from {FEATURES_FILE}")
    if not os.path.exists(FEATURES_FILE):
        raise FileNotFoundError(f"Features file not found: {FEATURES_FILE}")

    df = pd.read_parquet(FEATURES_FILE)
    df["tourney_date"] = pd.to_datetime(df["tourney_date"])
    print(f"[backlog] Loaded {len(df):,} matches")

    # Slice to the relevant window
    if days is not None:
        cutoff = pd.Timestamp.today() - pd.Timedelta(days=days)
        df = df[df["tourney_date"] >= cutoff].copy()
        print(f"[backlog] Filtered to last {days} days -> {len(df):,} matches")
    else:
        df = df.copy()
        print(f"[backlog] Scoring all {len(df):,} matches (full history)")

    if df.empty:
        print("[backlog] No matches in window — writing empty file")
        pd.DataFrame(columns=KEEP_COLS).to_parquet(OUTPUT_FILE, index=False)
        return

    # Load model
    print(f"[backlog] Loading model from {MODEL_FILE}")
    if not os.path.exists(MODEL_FILE):
        raise FileNotFoundError(f"Model file not found: {MODEL_FILE}")

    from predict import load_model
    from tennis_analytics.data_contract import ensure_observed_at
    model_data = load_model(MODEL_FILE)
    model = model_data["model"]
    feature_names = model_data["feature_names"]

    # Score the full backlog in one batch. Per-row predict_proba calls made a
    # 17k-row audit take minutes; batching keeps the nightly job near-instant.
    n = len(df)
    matrix = df[feature_names].to_numpy(dtype=float)
    valid = np.isfinite(matrix).all(axis=1)
    probs = np.full(n, np.nan, dtype=float)
    if valid.any():
        probs[valid] = model.predict_proba(matrix[valid])[:, 1]
    print(f"[backlog] Scored {valid.sum():,}/{n:,} complete feature rows")

    winner_ids = df.get("winner_id", df["winner_name"]).astype(str)
    loser_ids = df.get("loser_id", df["loser_name"]).astype(str)
    winner_is_a = winner_ids.str.casefold() <= loser_ids.str.casefold()
    player_a_ids = np.where(winner_is_a, winner_ids, loser_ids)
    player_b_ids = np.where(winner_is_a, loser_ids, winner_ids)
    player_a_names = np.where(winner_is_a, df["winner_name"], df["loser_name"])
    player_b_names = np.where(winner_is_a, df["loser_name"], df["winner_name"])
    probability_a = np.where(winner_is_a, probs, 1.0 - probs)
    actual_a = winner_is_a.astype(int)
    market_w = pd.to_numeric(df.get("mkt_prob_w"), errors="coerce").to_numpy(float)
    market_a = np.where(winner_is_a, market_w, 1.0 - market_w)
    winner_odds = pd.to_numeric(df.get("AvgW", np.nan), errors="coerce")
    loser_odds = pd.to_numeric(df.get("AvgL", np.nan), errors="coerce")
    odds_a = np.where(winner_is_a, winner_odds, loser_odds)
    match_ids = [
        hashlib.sha256(
            f"{row.tourney_id}|{row.match_num}|{winner_id}|{loser_id}".encode()
        ).hexdigest()[:20]
        for row, winner_id, loser_id in zip(df.itertuples(index=False), winner_ids, loser_ids)
    ]

    df["model_prob_w"] = probs
    df["match_id"] = match_ids
    df["player_a_id"] = player_a_ids
    df["player_b_id"] = player_b_ids
    df["player_a_name"] = player_a_names
    df["player_b_name"] = player_b_names
    df["model_probability_a"] = probability_a
    df["actual_a"] = actual_a
    scored_at = ensure_observed_at()
    df["prediction_time"] = scored_at
    df["observed_at"] = scored_at
    df["forecast_for"] = df["tourney_date"].dt.tz_localize("UTC", nonexistent="shift_forward", ambiguous="NaT")
    df["model_version"] = model_data.get("model_version", model_data.get("train_date", "unknown"))
    # Historical recomputation is auditable but cannot be represented as a
    # frozen pre-match forecast. Future live writers set this flag true.
    df["pre_match_frozen"] = False
    df["market_probability_a"] = market_a
    df["selection_odds_a"] = odds_a
    df["closing_odds_a"] = odds_a

    # Keep only wanted columns (fill missing ones with NaN)
    out_cols = [c for c in KEEP_COLS if c in df.columns]
    out = df[out_cols].sort_values("tourney_date", ascending=False).reset_index(drop=True)

    out.to_parquet(OUTPUT_FILE, index=False)
    print(f"[backlog] Saved -> {OUTPUT_FILE}  ({len(out):,} rows)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pre-compute prediction backlog")
    group  = parser.add_mutually_exclusive_group()
    group.add_argument("--days", type=int, default=90,
                       help="Number of days of history to score (default: 90)")
    group.add_argument("--all",  action="store_true",
                       help="Score the entire match history (slow)")
    args = parser.parse_args()
    main(days=None if args.all else args.days)
