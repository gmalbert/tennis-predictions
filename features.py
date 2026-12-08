"""
features.py
-----------
Build the feature matrix used for model training and live prediction.

Input:  tml-data/YYYY.csv (all years, for ELO seeding)
        tml-data/atp_2020_2025_with_odds.csv (historical odds)
        data_files/kaggle_tennis_opening_odds.parquet (timestamp-safe overlay)
        tml-data/2026.csv (current year, no odds yet)
Output: data_files/features_2020_present.parquet  (and .csv fallback)

Run:    python features.py
        python features.py --csv   (also write CSV)

Design notes
------------
- ELO is computed from 1968 onward so that 2020 values are properly seeded,
  but only rows with tourney_date >= 2020-01-01 are written to the output.
- All rolling statistics look back only over completed past matches — no leakage.
- Each output row represents one match in winner/loser orientation.
  Downstream models should randomise perspective (swap w/l with 50% probability)
  to remove the "winner first" bias.
"""

import argparse
import os
import glob
from collections import defaultdict, deque

import numpy as np
import pandas as pd

# ── Config ────────────────────────────────────────────────────────────────────
TRAIN_START  = pd.Timestamp("2020-01-01")
TML_DIR      = "tml-data"
OUT_DIR      = "data_files"
OUT_PARQUET  = os.path.join(OUT_DIR, "features_2020_present.parquet")
OUT_CSV      = os.path.join(OUT_DIR, "features_2020_present.csv")
KAGGLE_OPENING_ODDS = os.path.join(OUT_DIR, "kaggle_tennis_opening_odds.parquet")

ELO_K           = 32
ELO_INIT        = 1500
ROLLING_WINDOW  = 20    # matches for recent form
SURFACE_WINDOW  = 20    # matches per surface for surface form
SURFACE_RATING_PRIOR_POINTS = 400.0
OPPONENT_ELO_WEIGHT_SCALE = 400.0
OPPONENT_ELO_WEIGHT_MIN = 0.50
OPPONENT_ELO_WEIGHT_MAX = 2.00
SURFACE_RATING_MATCH_DECAY = 0.97

SURFACES = ["Hard", "Clay", "Grass", "Carpet"]

# Feature columns used for model training (signed diffs — winner perspective)
FEATURE_COLS = [
    "elo_diff",
    "surface_elo_diff",
    "total_elo_diff",
    "h2h_diff",
    "form_diff",
    "rank_diff",
    "height_diff",
    "age_diff",
    "serve_point_diff",
    "return_win_diff",
    "surface_serve_strength_diff",
    "surface_return_strength_diff",
    "surface_strength_reliability_diff",
    "tiebreak_win_diff",
    "h2h_surface_diff",
    "h2h_last3_diff",
    "days_consecutive_diff",
    "round_number",
    "rank_change_52w_diff",
    "momentum_diff",
    "fatigue_diff",
    "travel_km_diff",
    "timezone_shift_diff",
    "minutes_7d_diff",
    "previous_week_depth_diff",
    "qualifier_diff",
    "ranking_mismatch",
    "surface_speed",
    "handedness_matchup",
    "surface_enc",
    "best_of",
    "mkt_prob_diff",   # market implied prob diff (2*mkt_prob_w - 1); 0 when unavailable
]

# Context columns describe the match rather than a player orientation and must
# not be negated when the canonical player-A target is swapped.
UNSIGNED_FEATURE_COLS = {
    "round_number", "ranking_mismatch", "surface_speed", "surface_enc", "best_of",
}


# ── 1. Load & clean all TML main-tour data ────────────────────────────────────

def _load_tml_all() -> pd.DataFrame:
    """Load all annual main-tour TML CSVs from 1968 onwards."""
    files = sorted(glob.glob(os.path.join(TML_DIR, "[0-9][0-9][0-9][0-9].csv")))
    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f, low_memory=False)
            dfs.append(df)
        except Exception as e:
            print(f"  [warn] could not read {f}: {e}")
    combined = pd.concat(dfs, ignore_index=True)
    print(f"Loaded {len(combined):,} rows from {len(files)} TML main-tour files")
    return combined


def _merge_kaggle_opening_odds(
    matches: pd.DataFrame,
    overlay_path: str = KAGGLE_OPENING_ODDS,
) -> pd.DataFrame:
    """Attach validated Bet365 opening prices by stable TML match identity."""
    out = matches.copy()
    required = {
        "tml_tourney_id", "tml_winner_id", "tml_loser_id",
        "B365W_open", "B365L_open",
        "market_odds_stage", "market_odds_source",
    }
    if not os.path.exists(overlay_path):
        for column in (
            "B365W_open", "B365L_open", "market_odds_stage",
            "market_odds_source", "kaggle_source_match_id",
        ):
            out[column] = np.nan
        print(f"[warn] {overlay_path} not found - market feature will be neutral")
        return out

    overlay = pd.read_parquet(overlay_path)
    missing = required - set(overlay.columns)
    if missing:
        raise ValueError(f"Kaggle opening-odds overlay missing columns: {sorted(missing)}")
    overlay_key = ["tml_tourney_id", "tml_winner_id", "tml_loser_id"]
    if overlay[overlay_key].duplicated().any():
        raise ValueError("Kaggle opening-odds overlay contains duplicate TML match keys")
    if overlay["market_odds_stage"].ne("opening").any():
        raise ValueError("Kaggle feature overlay may contain opening prices only")
    for column in ("B365W_open", "B365L_open"):
        overlay[column] = pd.to_numeric(overlay[column], errors="coerce")
    invalid = overlay[["B365W_open", "B365L_open"]].le(1.0).any(axis=1)
    if invalid.any():
        raise ValueError("Kaggle opening-odds overlay contains invalid decimal odds")
    overlay = overlay.rename(columns={
        "tml_tourney_id": "tourney_id",
        "tml_match_num": "match_num",
        "tml_winner_id": "winner_id",
        "tml_loser_id": "loser_id",
        "source_match_id": "kaggle_source_match_id",
    })
    overlay["tourney_id"] = overlay["tourney_id"].astype(str)
    overlay["winner_id"] = overlay["winner_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    overlay["loser_id"] = overlay["loser_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    out["tourney_id"] = out["tourney_id"].astype(str)
    out["winner_id"] = out["winner_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    out["loser_id"] = out["loser_id"].astype(str).str.replace(r"\.0$", "", regex=True)
    columns = [
        "tourney_id", "winner_id", "loser_id", "B365W_open", "B365L_open",
        "market_odds_stage", "market_odds_source",
    ]
    if "kaggle_source_match_id" in overlay:
        columns.append("kaggle_source_match_id")
    out = out.merge(
        overlay[columns],
        on=["tourney_id", "winner_id", "loser_id"],
        how="left",
        validate="many_to_one",
    )
    print(
        f"Kaggle opening odds merged: {out['B365W_open'].notna().sum():,}/"
        f"{len(out):,} rows"
    )
    return out


def _clean(df: pd.DataFrame) -> pd.DataFrame:
    """Remove walkovers, retirements, and rows missing critical fields."""
    n0 = len(df)
    if "tour" not in df.columns:
        df["tour"] = "ATP"

    # Remove abandoned/incomplete matches
    bad_score = df["score"].str.contains(
        r"W/O|RET|DEF|Walkover|ABN|UNF", case=False, na=False
    )
    df = df[~bad_score].copy()

    # Require player IDs, surface, tourney_date
    df = df.dropna(subset=["winner_id", "loser_id", "surface", "tourney_date"])

    # Coerce types — player IDs are alphanumeric strings (e.g. "CD85"), keep as str
    df["winner_id"] = df["winner_id"].astype(str).str.strip()
    df["loser_id"]  = df["loser_id"].astype(str).str.strip()
    # Drop rows whose IDs look like NaN after string conversion
    df = df[~df["winner_id"].isin(["nan", "", "None"]) &
            ~df["loser_id"].isin(["nan", "", "None"])]
    df["tourney_date"] = pd.to_datetime(df["tourney_date"].astype(str), format="%Y%m%d", errors="coerce")
    df = df.dropna(subset=["tourney_date"])
    # Normalise match_num to float for consistent join with odds file
    df["match_num"] = pd.to_numeric(df["match_num"], errors="coerce")

    # Sort chronologically – critical for correct rolling computation
    df = df.sort_values(["tourney_date", "tourney_id", "match_num"]).reset_index(drop=True)

    print(f"After cleaning: {len(df):,} rows (removed {n0-len(df):,})")
    return df


# ── 2. ELO ────────────────────────────────────────────────────────────────────

def _elo_expected(r_a: float, r_b: float) -> float:
    return 1.0 / (1.0 + 10 ** ((r_b - r_a) / 400))


class EloRatingSystem:
    """
    ELO rating system with overall and surface-specific ratings.
    Player IDs are treated as strings (e.g. "CD85").
    """

    def __init__(self, k_factor: int = ELO_K, initial_rating: int = ELO_INIT):
        self.k_factor       = k_factor
        self.initial_rating = initial_rating
        self.ratings: dict[str, float] = {}
        self.surface_ratings: dict[str, dict[str, float]] = {s: {} for s in SURFACES}
        self.rating_history: dict[str, list[tuple[str, float]]] = {}

    def expected_score(self, player: float, opponent: float) -> float:
        return 1.0 / (1.0 + 10 ** ((opponent - player) / 400))

    def update_ratings(
        self, winner_id: str, loser_id: str, surface: str, date: str
    ) -> tuple[float, float, float, float]:
        """
        Update ratings after a match.
        Returns (winner_elo_before, loser_elo_before,
                 winner_surface_elo_before, loser_surface_elo_before).
        """
        w_elo = self.ratings.get(winner_id, self.initial_rating)
        l_elo = self.ratings.get(loser_id,  self.initial_rating)
        exp_w = self.expected_score(w_elo, l_elo)
        delta = self.k_factor * (1.0 - exp_w)
        self.ratings[winner_id] = w_elo + delta
        self.ratings[loser_id]  = l_elo - delta

        surf = surface if surface in self.surface_ratings else "Hard"
        w_surf = self.surface_ratings[surf].get(winner_id, self.initial_rating)
        l_surf = self.surface_ratings[surf].get(loser_id,  self.initial_rating)
        exp_ws = self.expected_score(w_surf, l_surf)
        delta_s = self.k_factor * (1.0 - exp_ws)
        self.surface_ratings[surf][winner_id] = w_surf + delta_s
        self.surface_ratings[surf][loser_id]  = l_surf - delta_s

        self.rating_history.setdefault(winner_id, []).append((date, self.ratings[winner_id]))
        self.rating_history.setdefault(loser_id,  []).append((date, self.ratings[loser_id]))
        return w_elo, l_elo, w_surf, l_surf

    def get_rating(self, player_id: str) -> float:
        return self.ratings.get(player_id, self.initial_rating)

    def get_surface_rating(self, player_id: str, surface: str) -> float:
        surf = surface if surface in self.surface_ratings else "Hard"
        return self.surface_ratings[surf].get(player_id, self.initial_rating)

    def get_top_players(self, n: int = 20) -> list[tuple[str, float]]:
        return sorted(self.ratings.items(), key=lambda x: x[1], reverse=True)[:n]


class FeatureEngineer:
    """
    Stateful feature engineer for online / live inference.
    Call update() for each completed match (in chronological order),
    then get_prediction_features() for a future match.
    """

    def __init__(self):
        self.elo_system    = EloRatingSystem()
        self.h2h: dict[tuple[str, str], int]   = {}
        self.recent_matches: dict[str, list[int]] = {}
        self.recent_window = ROLLING_WINDOW

    def update(self, winner_id: str, loser_id: str, surface: str, date: str) -> dict:
        """Record one completed match; return its pre-match feature dict."""
        w_elo, l_elo, w_surf, l_surf = self.elo_system.update_ratings(
            winner_id, loser_id, surface, date
        )
        h2h_w = self.h2h.get((winner_id, loser_id), 0)
        h2h_l = self.h2h.get((loser_id, winner_id), 0)
        self.h2h[(winner_id, loser_id)] = h2h_w + 1

        w_recent = self.recent_matches.get(winner_id, [])[-self.recent_window:]
        l_recent = self.recent_matches.get(loser_id,  [])[-self.recent_window:]
        w_form   = sum(w_recent) / len(w_recent) if w_recent else 0.5
        l_form   = sum(l_recent) / len(l_recent) if l_recent else 0.5
        self.recent_matches.setdefault(winner_id, []).append(1)
        self.recent_matches.setdefault(loser_id,  []).append(0)

        return {
            "winner_elo": w_elo, "loser_elo": l_elo,
            "elo_diff": w_elo - l_elo,
            "winner_surface_elo": w_surf, "loser_surface_elo": l_surf,
            "surface_elo_diff": w_surf - l_surf,
            "total_elo_diff": (w_elo + w_surf) - (l_elo + l_surf),
            "h2h_winner": h2h_w, "h2h_loser": h2h_l,
            "h2h_diff": h2h_w - h2h_l,
            "winner_form": w_form, "loser_form": l_form,
            "form_diff": w_form - l_form,
        }

    def get_prediction_features(self, p1_id: str, p2_id: str, surface: str) -> dict:
        """Return feature vector for a *future* match (no outcome known yet)."""
        elo1  = self.elo_system.get_rating(p1_id)
        elo2  = self.elo_system.get_rating(p2_id)
        s1    = self.elo_system.get_surface_rating(p1_id, surface)
        s2    = self.elo_system.get_surface_rating(p2_id, surface)
        h2h1  = self.h2h.get((p1_id, p2_id), 0)
        h2h2  = self.h2h.get((p2_id, p1_id), 0)
        r1    = self.recent_matches.get(p1_id, [])[-self.recent_window:]
        r2    = self.recent_matches.get(p2_id, [])[-self.recent_window:]
        f1    = sum(r1) / len(r1) if r1 else 0.5
        f2    = sum(r2) / len(r2) if r2 else 0.5
        return {
            "elo_diff":         elo1 - elo2,
            "surface_elo_diff": s1   - s2,
            "total_elo_diff":   (elo1 + s1) - (elo2 + s2),
            "h2h_diff":         h2h1 - h2h2,
            "form_diff":        f1   - f2,
        }

    def get_elo_system(self) -> EloRatingSystem:
        return self.elo_system


def _compute_elo(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute overall and surface-specific ELO for each row.
    Returns df with new columns:
        elo_pre_w, elo_pre_l, elo_surf_pre_w, elo_surf_pre_l
    """
    ratings: dict[str, float] = defaultdict(lambda: float(ELO_INIT))
    surf_ratings: dict[str, dict[str, float]] = {
        s: defaultdict(lambda: float(ELO_INIT)) for s in SURFACES
    }

    elo_pre_w, elo_pre_l = [], []
    elo_surf_pre_w, elo_surf_pre_l = [], []

    for row in df.itertuples(index=False):
        w, l = row.winner_id, row.loser_id
        surf = str(row.surface).strip().capitalize()
        if surf not in SURFACES:
            surf = "Hard"  # default

        # Record pre-match ratings
        rw = ratings[w]
        rl = ratings[l]
        rw_s = surf_ratings[surf][w]
        rl_s = surf_ratings[surf][l]

        elo_pre_w.append(rw)
        elo_pre_l.append(rl)
        elo_surf_pre_w.append(rw_s)
        elo_surf_pre_l.append(rl_s)

        # Update overall ELO
        exp_w = _elo_expected(rw, rl)
        delta = ELO_K * (1.0 - exp_w)
        ratings[w] = rw + delta
        ratings[l] = rl - delta

        # Update surface ELO
        exp_ws = _elo_expected(rw_s, rl_s)
        delta_s = ELO_K * (1.0 - exp_ws)
        surf_ratings[surf][w] = rw_s + delta_s
        surf_ratings[surf][l] = rl_s - delta_s

    df = df.copy()
    df["elo_pre_w"]      = elo_pre_w
    df["elo_pre_l"]      = elo_pre_l
    df["elo_surf_pre_w"] = elo_surf_pre_w
    df["elo_surf_pre_l"] = elo_surf_pre_l
    print("ELO computed.")
    return df


# ── 3. Rolling per-player stats ───────────────────────────────────────────────

def _as_float(value):
    if value is None:
        return None
    if isinstance(value, str):
        value = value.strip()
        if value == "":
            return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if np.isnan(value):
        return None
    return value


def _safe_pct(num, denom):
    """Return num/denom as a percentage, or NaN if denom == 0 or either is None."""
    num = _as_float(num)
    denom = _as_float(denom)
    if num is not None and denom is not None and denom > 0:
        return 100.0 * num / denom
    return np.nan


def _rolling_serve(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each match, compute the rolling average serve stats
    (1stIn%, 1stWon%, 2ndWon%, bpSaved%) over the last ROLLING_WINDOW matches
    for both winner and loser.
    """
    # We need per-player rolling stats.
    # Build a per-player match history as we iterate chronologically.
    player_recent: dict[str, list[dict]] = defaultdict(list)

    def _avg(pid: int, key: str) -> float:
        vals = [m[key] for m in player_recent[pid] if m[key] is not np.nan]
        return float(np.mean(vals)) if vals else np.nan

    cols = {
        "serve_1stIn_w":   [], "serve_1stIn_l":   [],
        "serve_1stWon_w":  [], "serve_1stWon_l":  [],
        "serve_2ndWon_w":  [], "serve_2ndWon_l":  [],
        "serve_bpSaved_w": [], "serve_bpSaved_l": [],
        "serve_aceRate_w": [], "serve_aceRate_l": [],
        "serve_dfRate_w": [], "serve_dfRate_l": [],
        "return_win_pct_w": [], "return_win_pct_l": [],
        "break_pts_converted_w": [], "break_pts_converted_l": [],
        "tiebreak_win_pct_w": [], "tiebreak_win_pct_l": [],
        "recent_win_rate_w": [], "recent_win_rate_l": [],
    }

    for row in df.itertuples(index=False):
        w, l = row.winner_id, row.loser_id

        # Snapshot averages BEFORE this match
        for suffix, pid in [("w", w), ("l", l)]:
            history = player_recent[pid][-ROLLING_WINDOW:]
            if history:
                wins   = sum(1 for m in history if m["won"])
                wrate  = wins / len(history)
                vals_1in  = [m["1stIn"]  for m in history if m["1stIn"]  is not np.nan and not np.isnan(m["1stIn"])]
                vals_1won = [m["1stWon"] for m in history if m["1stWon"] is not np.nan and not np.isnan(m["1stWon"])]
                vals_2won = [m["2ndWon"] for m in history if m["2ndWon"] is not np.nan and not np.isnan(m["2ndWon"])]
                vals_bp   = [m["bpSaved"] for m in history if m["bpSaved"] is not np.nan and not np.isnan(m["bpSaved"])]
                vals_ace  = [m["aceRate"] for m in history if pd.notna(m["aceRate"])]
                vals_df   = [m["dfRate"] for m in history if pd.notna(m["dfRate"])]
                vals_ret  = [m["returnWon"] for m in history if pd.notna(m["returnWon"])]
                vals_bpc  = [m["bpConverted"] for m in history if pd.notna(m["bpConverted"])]
                vals_tb   = [m["tiebreakWon"] for m in history if pd.notna(m["tiebreakWon"])]
                avg1in  = float(np.mean(vals_1in))  if vals_1in  else np.nan
                avg1won = float(np.mean(vals_1won)) if vals_1won else np.nan
                avg2won = float(np.mean(vals_2won)) if vals_2won else np.nan
                avgbp   = float(np.mean(vals_bp))   if vals_bp   else np.nan
                avgace  = float(np.mean(vals_ace))  if vals_ace  else np.nan
                avgdf   = float(np.mean(vals_df))   if vals_df   else np.nan
                avgret  = float(np.mean(vals_ret))  if vals_ret  else np.nan
                avgbpc  = float(np.mean(vals_bpc))  if vals_bpc  else np.nan
                avgtb   = float(np.mean(vals_tb))   if vals_tb   else np.nan
            else:
                wrate = avg1in = avg1won = avg2won = avgbp = np.nan
                avgace = avgdf = avgret = avgbpc = avgtb = np.nan

            cols[f"recent_win_rate_{suffix}"].append(wrate)
            cols[f"serve_1stIn_{suffix}"].append(avg1in)
            cols[f"serve_1stWon_{suffix}"].append(avg1won)
            cols[f"serve_2ndWon_{suffix}"].append(avg2won)
            cols[f"serve_bpSaved_{suffix}"].append(avgbp)
            cols[f"serve_aceRate_{suffix}"].append(avgace)
            cols[f"serve_dfRate_{suffix}"].append(avgdf)
            cols[f"return_win_pct_{suffix}"].append(avgret)
            cols[f"break_pts_converted_{suffix}"].append(avgbpc)
            cols[f"tiebreak_win_pct_{suffix}"].append(avgtb)

        # Append this match to each player's history
        def _srv_pct(svpt_col, won_col, row):
            svpt = _as_float(getattr(row, svpt_col, None))
            won  = _as_float(getattr(row, won_col, None))
            if svpt is not None and svpt > 0 and won is not None:
                return 100.0 * won / svpt
            return np.nan

        def _1stIn_pct(row, prefix):
            svpt = _as_float(getattr(row, f"{prefix}_svpt", None))
            inn  = _as_float(getattr(row, f"{prefix}_1stIn", None))
            if svpt is not None and svpt > 0 and inn is not None:
                return 100.0 * inn / svpt
            return np.nan

        def _rate(num_col, denom_col, row):
            return _safe_pct(getattr(row, num_col, None), getattr(row, denom_col, None))

        def _return_pct(row, opponent_prefix):
            svpt = _as_float(getattr(row, f"{opponent_prefix}_svpt", None))
            first = _as_float(getattr(row, f"{opponent_prefix}_1stWon", None))
            second = _as_float(getattr(row, f"{opponent_prefix}_2ndWon", None))
            if svpt and first is not None and second is not None:
                return 100.0 * (1.0 - (first + second) / svpt)
            return np.nan

        score_text = str(getattr(row, "score", ""))
        has_tiebreak = "(" in score_text
        w_rec = {
            "won":     True,
            "1stIn":   _1stIn_pct(row, "w"),
            "1stWon":  _srv_pct("w_1stIn", "w_1stWon", row),
            "2ndWon":  _srv_pct("w_svpt",  "w_2ndWon",  row),
            "bpSaved": _safe_pct(getattr(row, "w_bpSaved", None),
                                  getattr(row, "w_bpFaced", None)),
            "aceRate": _rate("w_ace", "w_svpt", row),
            "dfRate": _rate("w_df", "w_svpt", row),
            "returnWon": _return_pct(row, "l"),
            "bpConverted": _safe_pct(
                (_as_float(getattr(row, "l_bpFaced", None)) or 0) - (_as_float(getattr(row, "l_bpSaved", None)) or 0),
                getattr(row, "l_bpFaced", None),
            ),
            "tiebreakWon": 100.0 if has_tiebreak else np.nan,
        }
        l_rec = {
            "won":     False,
            "1stIn":   _1stIn_pct(row, "l"),
            "1stWon":  _srv_pct("l_1stIn", "l_1stWon", row),
            "2ndWon":  _srv_pct("l_svpt",  "l_2ndWon",  row),
            "bpSaved": _safe_pct(getattr(row, "l_bpSaved", None),
                                  getattr(row, "l_bpFaced", None)),
            "aceRate": _rate("l_ace", "l_svpt", row),
            "dfRate": _rate("l_df", "l_svpt", row),
            "returnWon": _return_pct(row, "w"),
            "bpConverted": _safe_pct(
                (_as_float(getattr(row, "w_bpFaced", None)) or 0) - (_as_float(getattr(row, "w_bpSaved", None)) or 0),
                getattr(row, "w_bpFaced", None),
            ),
            "tiebreakWon": 0.0 if has_tiebreak else np.nan,
        }

        player_recent[w].append(w_rec)
        player_recent[l].append(l_rec)
        # Keep only the most recent window to bound memory
        if len(player_recent[w]) > ROLLING_WINDOW * 2:
            player_recent[w] = player_recent[w][-ROLLING_WINDOW:]
        if len(player_recent[l]) > ROLLING_WINDOW * 2:
            player_recent[l] = player_recent[l][-ROLLING_WINDOW:]

    df = df.copy()
    for col, vals in cols.items():
        df[col] = vals
    print("Rolling serve stats computed.")
    return df


# ── 4. Surface-adjusted, opponent-weighted serve / return strength ────────────

def _surface_adjusted_serve_strength(df: pd.DataFrame) -> pd.DataFrame:
    """Build leakage-safe player surface serve/return ratings.

    Each prior match contributes serve and return points on the current surface.
    Observations are weighted by the opponent's *pre-match* surface Elo, so a
    performance against a stronger opponent has more influence.  The weighted
    rates are empirically shrunk to a chronological surface baseline; this keeps
    cold-start and thin surface samples near a reasonable tour-level value.
    """
    totals: dict[tuple[str, str], dict[str, float]] = defaultdict(
        lambda: {
            "serve_won": 0.0, "serve_total": 0.0,
            "return_won": 0.0, "return_total": 0.0,
            "matches": 0.0,
        }
    )
    baseline_won: dict[str, float] = defaultdict(float)
    baseline_total: dict[str, float] = defaultdict(float)

    output = {
        "surface_serve_strength_w": [], "surface_serve_strength_l": [],
        "surface_return_strength_w": [], "surface_return_strength_l": [],
        "surface_strength_reliability_w": [], "surface_strength_reliability_l": [],
        "surface_strength_matches_w": [], "surface_strength_matches_l": [],
    }

    def normalise_surface(value) -> str:
        surface = str(value).strip().capitalize()
        return surface if surface in SURFACES else "Hard"

    def opponent_weight(elo) -> float:
        value = _as_float(elo)
        if value is None:
            value = float(ELO_INIT)
        return float(np.clip(
            np.exp((value - ELO_INIT) / OPPONENT_ELO_WEIGHT_SCALE),
            OPPONENT_ELO_WEIGHT_MIN,
            OPPONENT_ELO_WEIGHT_MAX,
        ))

    def estimate(pid: str, surface: str) -> tuple[float, float, float, int]:
        history = totals[(pid, surface)]
        surface_total = baseline_total[surface]
        baseline = (
            baseline_won[surface] / surface_total if surface_total > 0 else 0.62
        )
        # Return points won are the complement of opponent serve points won;
        # both rate estimates use the same broad, surface-specific baseline.
        weighted_serve_won = history["serve_won"]
        weighted_serve_total = history["serve_total"]
        weighted_return_won = history["return_won"]
        weighted_return_total = history["return_total"]
        serve = (weighted_serve_won + baseline * SURFACE_RATING_PRIOR_POINTS) / (
            weighted_serve_total + SURFACE_RATING_PRIOR_POINTS
        )
        return_baseline = 1.0 - baseline
        ret = (weighted_return_won + return_baseline * SURFACE_RATING_PRIOR_POINTS) / (
            weighted_return_total + SURFACE_RATING_PRIOR_POINTS
        )
        reliability = min(weighted_serve_total, weighted_return_total) / (
            min(weighted_serve_total, weighted_return_total) + SURFACE_RATING_PRIOR_POINTS
        )
        return float(serve), float(ret), float(reliability), int(history["matches"])

    def points(row, prefix: str) -> tuple[float | None, float | None]:
        total = _as_float(getattr(row, f"{prefix}_svpt", None))
        first = _as_float(getattr(row, f"{prefix}_1stWon", None))
        second = _as_float(getattr(row, f"{prefix}_2ndWon", None))
        won = first + second if first is not None and second is not None else None
        if total is None or total <= 0 or won is None or won < 0 or won > total:
            return None, None
        return won, total

    def update(pid: str, surface: str, serve_won: float, serve_total: float,
               return_won: float, return_total: float, opponent_elo) -> None:
        """Exponentially decay a player's past surface evidence, then add a match."""
        history = totals[(pid, surface)]
        for key in ("serve_won", "serve_total", "return_won", "return_total"):
            history[key] *= SURFACE_RATING_MATCH_DECAY
        weight = opponent_weight(opponent_elo)
        history["serve_won"] += weight * serve_won
        history["serve_total"] += weight * serve_total
        history["return_won"] += weight * return_won
        history["return_total"] += weight * return_total
        history["matches"] += 1.0

    for row in df.itertuples(index=False):
        surface = normalise_surface(row.surface)
        for suffix, pid in (("w", str(row.winner_id)), ("l", str(row.loser_id))):
            serve, ret, reliability, matches = estimate(pid, surface)
            output[f"surface_serve_strength_{suffix}"].append(serve)
            output[f"surface_return_strength_{suffix}"].append(ret)
            output[f"surface_strength_reliability_{suffix}"].append(reliability)
            output[f"surface_strength_matches_{suffix}"].append(matches)

        w_serve_won, w_serve_total = points(row, "w")
        l_serve_won, l_serve_total = points(row, "l")
        if w_serve_total is not None:
            baseline_won[surface] += w_serve_won
            baseline_total[surface] += w_serve_total
        if l_serve_total is not None:
            baseline_won[surface] += l_serve_won
            baseline_total[surface] += l_serve_total

        # Update only after taking the pre-match snapshot above.  Running,
        # exponentially decayed totals avoid rescanning a player's entire
        # match history on each daily feature rebuild.
        if w_serve_total is not None and l_serve_total is not None:
            update(str(row.winner_id), surface, w_serve_won, w_serve_total,
                   l_serve_total - l_serve_won, l_serve_total,
                   getattr(row, "elo_surf_pre_l", None))
            update(str(row.loser_id), surface, l_serve_won, l_serve_total,
                   w_serve_total - w_serve_won, w_serve_total,
                   getattr(row, "elo_surf_pre_w", None))

    data = df.copy()
    for column, values in output.items():
        data[column] = values
    print("Surface-adjusted opponent-weighted serve/return strengths computed.")
    return data


# ── 5. Surface win rate ────────────────────────────────────────────────────────

def _surface_win_rate(df: pd.DataFrame) -> pd.DataFrame:
    """Win rate on the specific surface of this match, last SURFACE_WINDOW appearances."""
    surf_history: dict[tuple[str, str], list[bool]] = defaultdict(list)

    swr_w, swr_l = [], []
    for row in df.itertuples(index=False):
        w, l = row.winner_id, row.loser_id
        surf = str(row.surface).strip().capitalize()

        wh = surf_history[(w, surf)][-SURFACE_WINDOW:]
        lh = surf_history[(l, surf)][-SURFACE_WINDOW:]

        swr_w.append(sum(wh) / len(wh) if wh else np.nan)
        swr_l.append(sum(lh) / len(lh) if lh else np.nan)

        surf_history[(w, surf)].append(True)
        surf_history[(l, surf)].append(False)

    df = df.copy()
    df["surface_win_rate_w"] = swr_w
    df["surface_win_rate_l"] = swr_l
    print("Surface win rates computed.")
    return df


# ── 5. H2H ────────────────────────────────────────────────────────────────────

def _h2h(df: pd.DataFrame) -> pd.DataFrame:
    """Head-to-head wins for both players in each match, up to but not including the match."""
    h2h_counts: dict[tuple, int] = defaultdict(int)
    surface_counts: dict[tuple, int] = defaultdict(int)
    recent_results: dict[tuple[str, str], list[str]] = defaultdict(list)

    h2h_w, h2h_l = [], []
    h2h_surface_w, h2h_surface_l = [], []
    h2h_last3_w, h2h_last3_l = [], []
    for row in df.itertuples(index=False):
        w, l    = str(row.winner_id), str(row.loser_id)
        surface = str(row.surface).strip().capitalize()
        lo, hi  = (w, l) if w < l else (l, w)  # lexicographic canonical order
        key_wl  = (lo, hi, w)   # canonical pair + winner
        key_lw  = (lo, hi, l)

        h2h_w.append(h2h_counts[key_wl])
        h2h_l.append(h2h_counts[key_lw])
        h2h_surface_w.append(surface_counts[(lo, hi, surface, w)])
        h2h_surface_l.append(surface_counts[(lo, hi, surface, l)])
        prior = recent_results[(lo, hi)][-3:]
        h2h_last3_w.append(sum(1 for player_id in prior if player_id == w))
        h2h_last3_l.append(sum(1 for player_id in prior if player_id == l))

        h2h_counts[key_wl] += 1
        surface_counts[(lo, hi, surface, w)] += 1
        recent_results[(lo, hi)].append(w)

    df = df.copy()
    df["h2h_wins_w"] = h2h_w
    df["h2h_wins_l"] = h2h_l
    df["h2h_surface_w"] = h2h_surface_w
    df["h2h_surface_l"] = h2h_surface_l
    df["h2h_last3_w"] = h2h_last3_w
    df["h2h_last3_l"] = h2h_last3_l
    print("H2H counts computed.")
    return df


# ── 6. Market implied probability ─────────────────────────────────────────────

def _market_features(
    df: pd.DataFrame,
    allow_untimestamped_closing_odds: bool = False,
) -> pd.DataFrame:
    """
    Derive market implied probabilities from validated opening prices.

    Historical Avg/Pinnacle/Bet365 fields are closing or lack observation
    timestamps.  They are excluded by default and can only be restored for a
    controlled legacy comparison with ``allow_untimestamped_closing_odds``.
    Result: mkt_prob_w in [0,1], representing the market's win probability for
    the winner.
    """
    def _implied_prob(row, w_col, l_col):
        w_odds = getattr(row, w_col, None)
        l_odds = getattr(row, l_col, None)
        try:
            w_odds = float(w_odds)
            l_odds = float(l_odds)
            if w_odds > 1 and l_odds > 1:
                raw_w = 1.0 / w_odds
                raw_l = 1.0 / l_odds
                total = raw_w + raw_l  # normalise to remove overround
                return raw_w / total
        except (TypeError, ValueError):
            pass
        return np.nan

    probs, stages, sources = [], [], []
    for row in df.itertuples(index=False):
        p = _implied_prob(row, "B365W_open", "B365L_open")
        stage = "opening" if not np.isnan(p) else None
        source = getattr(row, "market_odds_source", None) if stage else None
        if np.isnan(p) and allow_untimestamped_closing_odds:
            for w_col, l_col, fallback_source in (
                ("AvgW", "AvgL", "tml_avg_untimestamped"),
                ("PSW", "PSL", "tml_pinnacle_untimestamped"),
                ("B365W", "B365L", "tml_bet365_untimestamped"),
            ):
                p = _implied_prob(row, w_col, l_col)
                if not np.isnan(p):
                    stage, source = "untimestamped", fallback_source
                    break
        probs.append(p)
        stages.append(stage)
        sources.append(source)

    df = df.copy()
    df["mkt_prob_w"] = probs
    df["market_odds_stage"] = stages
    df["market_odds_source"] = sources
    # Signed diff: 2*p - 1  → ranges from -1 (market strongly favours loser) to +1 (strongly favours winner)
    # Rows without odds get 0.0 so the signal is neutral rather than dropped from training.
    df["mkt_prob_diff"] = df["mkt_prob_w"].apply(
        lambda p: 2.0 * p - 1.0 if not np.isnan(p) else 0.0
    )
    filled = sum(1 for p in probs if not np.isnan(p))
    policy = "opening only" if not allow_untimestamped_closing_odds else "opening + legacy untimestamped"
    print(
        f"Market prob ({policy}): {filled:,}/{len(df):,} rows filled "
        f"({filled/len(df)*100:.1f}%)"
    )
    return df


# ── 7. Rank features ──────────────────────────────────────────────────────────

def _rank_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    wr = pd.to_numeric(df["winner_rank"], errors="coerce")
    lr = pd.to_numeric(df["loser_rank"],  errors="coerce")
    df["rank_diff"]  = lr - wr       # positive = winner ranked higher (better)
    df["rank_ratio"] = wr / lr.replace(0, np.nan)
    return df


# ── 8. Encode categoricals ────────────────────────────────────────────────────

LEVEL_MAP = {"G": 4, "M": 3, "A": 2, "B": 1, "C": 0, "D": 0, "F": 2, "O": 1}
ROUND_MAP = {
    "F": 7, "SF": 6, "QF": 5, "R16": 4, "R32": 3,
    "R64": 2, "R128": 1, "RR": 3, "BR": 4,
}
SURFACE_MAP = {"Hard": 0, "Clay": 1, "Grass": 2, "Carpet": 3}

def _encode(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["tourney_level_enc"] = df["tourney_level"].map(LEVEL_MAP).fillna(1).astype(int)
    df["surface_enc"]       = df["surface"].str.strip().str.capitalize().map(SURFACE_MAP).fillna(0).astype(int)
    df["round_enc"]         = df["round"].map(ROUND_MAP).fillna(2).astype(int)
    df["best_of"]           = pd.to_numeric(df.get("best_of", 3), errors="coerce").fillna(3).astype(int)
    return df


# ── 9. Diff features (FEATURE_COLS) ───────────────────────────────────────────

def _diff_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the 8 signed diff features that make up FEATURE_COLS.
    rank_diff is already computed by _rank_features() with the correct sign;
    this function adds the remaining 7 composite diffs.
    """
    df = df.copy()
    df["elo_diff"]         = df["elo_pre_w"]      - df["elo_pre_l"]
    df["surface_elo_diff"] = df["elo_surf_pre_w"] - df["elo_surf_pre_l"]
    df["total_elo_diff"]   = (
        (df["elo_pre_w"] + df["elo_surf_pre_w"])
        - (df["elo_pre_l"] + df["elo_surf_pre_l"])
    )
    df["h2h_diff"]  = df["h2h_wins_w"] - df["h2h_wins_l"]
    df["form_diff"] = df["recent_win_rate_w"] - df["recent_win_rate_l"]
    df["height_diff"] = (
        pd.to_numeric(df.get("winner_ht", np.nan), errors="coerce")
        - pd.to_numeric(df.get("loser_ht",  np.nan), errors="coerce")
    )
    df["age_diff"] = (
        pd.to_numeric(df.get("winner_age", np.nan), errors="coerce")
        - pd.to_numeric(df.get("loser_age",  np.nan), errors="coerce")
    )
    return df


# ── 10. Fatigue index ─────────────────────────────────────────────────────────

def _fatigue(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute fatigue features for winner and loser *before* each match:
      - days_since_last_w / _l : days elapsed since that player's previous match
      - matches_14d_w / _l     : number of matches played in the preceding 14 days
    """
    last_date: dict[str, pd.Timestamp] = {}
    match_dates: dict[str, deque[pd.Timestamp]] = defaultdict(deque)

    days_since_w, days_since_l = [], []
    m14d_w, m14d_l = [], []

    for row in df.itertuples(index=False):
        w, l   = row.winner_id, row.loser_id
        d      = row.tourney_date
        cutoff = d - pd.Timedelta(days=14)

        # Record BEFORE updating state
        dsw = int((d - last_date[w]).days) if w in last_date else np.nan
        dsl = int((d - last_date[l]).days) if l in last_date else np.nan
        for pid in (w, l):
            while match_dates[pid] and match_dates[pid][0] < cutoff:
                match_dates[pid].popleft()
        mw = len(match_dates[w])
        ml = len(match_dates[l])

        days_since_w.append(dsw)
        days_since_l.append(dsl)
        m14d_w.append(mw)
        m14d_l.append(ml)

        last_date[w] = d
        last_date[l] = d
        match_dates[w].append(d)
        match_dates[l].append(d)

    df = df.copy()
    df["days_since_last_w"] = days_since_w
    df["days_since_last_l"] = days_since_l
    df["matches_14d_w"]     = m14d_w
    df["matches_14d_l"]     = m14d_l
    print("Fatigue features computed.")
    return df


# ── 11. Momentum (streak) ─────────────────────────────────────────────────────

def _momentum(df: pd.DataFrame) -> pd.DataFrame:
    """
    Current consecutive win/loss streak before each match.
    streak_w > 0 : winner is on a winning run of that length.
    streak_l < 0 : loser is on a losing run of that magnitude.
    """
    streak: dict[str, int] = defaultdict(int)

    streak_w, streak_l = [], []
    for row in df.itertuples(index=False):
        w, l = row.winner_id, row.loser_id
        streak_w.append(streak[w])
        streak_l.append(streak[l])
        # After recording, update: winner extends positive run, loser extends negative
        streak[w] = max(streak[w], 0) + 1
        streak[l] = min(streak[l], 0) - 1

    df = df.copy()
    df["streak_w"] = streak_w
    df["streak_l"] = streak_l
    print("Momentum (streak) computed.")
    return df


def _advanced_context(df: pd.DataFrame) -> pd.DataFrame:
    """Leakage-safe ranking, pressure, stage, fatigue, and matchup features."""
    data = df.copy()
    rank_history: dict[str, deque[tuple[pd.Timestamp, float]]] = defaultdict(deque)
    rank_52w_baseline: dict[str, float] = {}
    result_history: dict[str, list[float]] = defaultdict(list)
    last_play_day: dict[str, pd.Timestamp] = {}
    consecutive_day_count: dict[str, int] = defaultdict(int)
    minutes_history: dict[str, deque[tuple[pd.Timestamp, float]]] = defaultdict(deque)
    minutes_7d_total: dict[str, float] = defaultdict(float)
    tournament_round: dict[tuple[str, str], int] = defaultdict(int)

    output: dict[str, list] = {
        "rank_change_52w_w": [], "rank_change_52w_l": [],
        "momentum_w": [], "momentum_l": [],
        "days_consecutive_w": [], "days_consecutive_l": [],
        "minutes_7d_w": [], "minutes_7d_l": [],
        "previous_week_depth_w": [], "previous_week_depth_l": [],
        "qualifier_w": [], "qualifier_l": [],
        "travel_km_w": [], "travel_km_l": [],
        "timezone_shift_w": [], "timezone_shift_l": [],
    }

    def rank_change(pid: str, current: float, day: pd.Timestamp) -> float:
        history = rank_history[pid]
        cutoff = day - pd.Timedelta(days=365)
        while history and history[0][0] <= cutoff:
            _, rank = history.popleft()
            rank_52w_baseline[pid] = rank
        baseline = rank_52w_baseline.get(pid, history[0][1] if history else current)
        # Positive means the player climbed the rankings.
        return baseline - current if np.isfinite(current) and np.isfinite(baseline) else 0.0

    def momentum(pid: str, n: int = 8) -> float:
        values = np.asarray(result_history[pid][-n:][::-1], dtype=float)
        if len(values) == 0:
            return 50.0
        weights = np.exp(-0.3 * np.arange(len(values)))
        return float(np.average(values, weights=weights) * 100.0)

    def consecutive_days(pid: str, day: pd.Timestamp) -> int:
        if pid not in last_play_day:
            return 0
        gap = (day.normalize() - last_play_day[pid].normalize()).days
        return consecutive_day_count[pid] if gap <= 1 else 0

    def estimated_minutes(score: str) -> float:
        games = 0
        for token in str(score).split():
            match = __import__("re").match(r"(\d+)-(\d+)", token)
            if match:
                games += int(match.group(1)) + int(match.group(2))
        return float(max(games, 12) * 4.2)

    for row in data.itertuples(index=False):
        day = row.tourney_date
        players = (("w", str(row.winner_id), _as_float(getattr(row, "winner_rank", np.nan))),
                   ("l", str(row.loser_id), _as_float(getattr(row, "loser_rank", np.nan))))
        for suffix, pid, rank in players:
            current_rank = rank if rank is not None else 500.0
            output[f"rank_change_52w_{suffix}"].append(rank_change(pid, current_rank, day))
            output[f"momentum_{suffix}"].append(momentum(pid))
            output[f"days_consecutive_{suffix}"].append(consecutive_days(pid, day))
            minute_cutoff = day - pd.Timedelta(days=7)
            while minutes_history[pid] and minutes_history[pid][0][0] < minute_cutoff:
                _, expired_minutes = minutes_history[pid].popleft()
                minutes_7d_total[pid] -= expired_minutes
            output[f"minutes_7d_{suffix}"].append(minutes_7d_total[pid])
            previous_iso = (day - pd.Timedelta(days=7)).isocalendar()
            previous_week_key = f"{previous_iso.year}-{previous_iso.week}"
            depth = tournament_round.get((pid, previous_week_key), 0)
            output[f"previous_week_depth_{suffix}"].append(depth)
            entry = str(getattr(row, "winner_entry" if suffix == "w" else "loser_entry", "") or "").upper()
            output[f"qualifier_{suffix}"].append(1 if entry in {"Q", "LL", "WC", "JE"} else 0)
            # Source data does not consistently include tournament coordinates.
            # These explicit neutral values keep the contract available for
            # schedule providers that do supply travel/time-zone observations.
            output[f"travel_km_{suffix}"].append(0.0)
            output[f"timezone_shift_{suffix}"].append(0.0)

        minutes = estimated_minutes(getattr(row, "score", ""))
        round_value = ROUND_MAP.get(str(getattr(row, "round", "")), 2)
        iso_week = day.isocalendar()
        week_key = f"{iso_week.year}-{iso_week.week}"
        for pid, won in ((str(row.winner_id), 1.0), (str(row.loser_id), 0.0)):
            if pid in last_play_day:
                gap = (day.normalize() - last_play_day[pid].normalize()).days
                if gap == 1:
                    consecutive_day_count[pid] += 1
                elif gap > 1:
                    consecutive_day_count[pid] = 1
            else:
                consecutive_day_count[pid] = 1
            last_play_day[pid] = day
            result_history[pid].append(won)
            minutes_history[pid].append((day, minutes))
            minutes_7d_total[pid] += minutes
            tournament_round[(pid, week_key)] = max(tournament_round[(pid, week_key)], round_value)
        rank_history[str(row.winner_id)].append((day, _as_float(getattr(row, "winner_rank", np.nan)) or 500.0))
        rank_history[str(row.loser_id)].append((day, _as_float(getattr(row, "loser_rank", np.nan)) or 500.0))

    for column, values in output.items():
        data[column] = values

    # Convert serve and return percentages into a serve-point approximation.
    for suffix in ("w", "l"):
        first_in = pd.to_numeric(data.get(f"serve_1stIn_{suffix}"), errors="coerce") / 100.0
        first_won = pd.to_numeric(data.get(f"serve_1stWon_{suffix}"), errors="coerce") / 100.0
        second_won = pd.to_numeric(data.get(f"serve_2ndWon_{suffix}"), errors="coerce") / 100.0
        data[f"serve_point_prob_{suffix}"] = (
            first_in * first_won + (1.0 - first_in) * second_won
        ).fillna(0.62).clip(0.35, 0.85)

    data["serve_point_diff"] = data["serve_point_prob_w"] - data["serve_point_prob_l"]
    data["return_win_diff"] = (
        pd.to_numeric(data["return_win_pct_w"], errors="coerce")
        - pd.to_numeric(data["return_win_pct_l"], errors="coerce")
    ).fillna(0.0)
    data["surface_serve_strength_diff"] = (
        data["surface_serve_strength_w"] - data["surface_serve_strength_l"]
    )
    data["surface_return_strength_diff"] = (
        data["surface_return_strength_w"] - data["surface_return_strength_l"]
    )
    data["surface_strength_reliability_diff"] = (
        data["surface_strength_reliability_w"]
        - data["surface_strength_reliability_l"]
    )
    data["tiebreak_win_diff"] = (
        pd.to_numeric(data["tiebreak_win_pct_w"], errors="coerce")
        - pd.to_numeric(data["tiebreak_win_pct_l"], errors="coerce")
    ).fillna(0.0)
    data["h2h_surface_diff"] = data["h2h_surface_w"] - data["h2h_surface_l"]
    data["h2h_last3_diff"] = data["h2h_last3_w"] - data["h2h_last3_l"]
    data["days_consecutive_diff"] = data["days_consecutive_l"] - data["days_consecutive_w"]
    data["rank_change_52w_diff"] = data["rank_change_52w_w"] - data["rank_change_52w_l"]
    data["momentum_diff"] = data["momentum_w"] - data["momentum_l"]
    data["minutes_7d_diff"] = data["minutes_7d_l"] - data["minutes_7d_w"]
    data["previous_week_depth_diff"] = data["previous_week_depth_l"] - data["previous_week_depth_w"]
    data["travel_km_diff"] = data["travel_km_l"] - data["travel_km_w"]
    data["timezone_shift_diff"] = data["timezone_shift_l"] - data["timezone_shift_w"]
    data["qualifier_diff"] = data["qualifier_l"] - data["qualifier_w"]
    data["round_number"] = data["round"].map(ROUND_MAP).fillna(2).astype(float)
    data["fatigue_diff"] = (
        (data["matches_14d_l"] - data["matches_14d_w"]) * 0.5
        + (data["days_since_last_w"].fillna(7) - data["days_since_last_l"].fillna(7)) * 0.05
        + data["minutes_7d_diff"] / 300.0
    )
    rank_gap = pd.to_numeric(data["rank_diff"], errors="coerce").fillna(0.0)
    elo_gap = pd.to_numeric(data["total_elo_diff"], errors="coerce").fillna(0.0)
    data["ranking_mismatch"] = np.where((rank_gap * elo_gap < 0) | ((rank_gap.abs() > 50) & (elo_gap.abs() < 50)), 1.0, 0.0)
    hand_w = data.get("winner_hand", pd.Series("U", index=data.index)).fillna("U").astype(str).str.upper()
    hand_l = data.get("loser_hand", pd.Series("U", index=data.index)).fillna("U").astype(str).str.upper()
    data["handedness_matchup"] = np.select(
        [(hand_w == "L") & (hand_l == "R"), (hand_w == "R") & (hand_l == "L")],
        [1.0, -1.0], default=0.0,
    )
    surface_baseline = data["surface"].astype(str).str.capitalize().map(
        {"Grass": 85.0, "Hard": 60.0, "Carpet": 78.0, "Clay": 30.0}
    ).fillna(55.0)
    serve_proxy = 50.0 + 250.0 * (
        (data["serve_point_prob_w"] + data["serve_point_prob_l"]) / 2.0 - 0.60
    )
    data["surface_speed"] = (0.7 * surface_baseline + 0.3 * serve_proxy).clip(0.0, 100.0)
    print("Advanced ranking, pressure, fatigue, and matchup context computed.")
    return data


# ── 12. Assemble output columns ───────────────────────────────────────────────

OUTPUT_COLS = [
    # Identity
    "tourney_id", "tourney_name", "tourney_date", "surface", "tourney_level",
    "tour",
    "round", "best_of", "match_num",
    # Encoded
    "tourney_level_enc", "surface_enc", "round_enc",
    # Players
    "winner_id", "winner_name", "winner_rank", "winner_age", "winner_ht", "winner_hand", "winner_ioc",
    "loser_id",  "loser_name",  "loser_rank",  "loser_age",  "loser_ht",  "loser_hand",  "loser_ioc",
    # ELO (raw pre-match)
    "elo_pre_w", "elo_pre_l", "elo_surf_pre_w", "elo_surf_pre_l",
    # FEATURE_COLS — signed diffs for model training
    "elo_diff", "surface_elo_diff", "total_elo_diff",
    "h2h_diff", "form_diff", "rank_diff", "height_diff", "age_diff",
    # Rank extras
    "rank_ratio",
    # Recent form (raw)
    "recent_win_rate_w", "recent_win_rate_l",
    "surface_win_rate_w", "surface_win_rate_l",
    # Serve stats
    "serve_1stIn_w",   "serve_1stIn_l",
    "serve_1stWon_w",  "serve_1stWon_l",
    "serve_2ndWon_w",  "serve_2ndWon_l",
    "serve_bpSaved_w", "serve_bpSaved_l",
    "serve_aceRate_w", "serve_aceRate_l", "serve_dfRate_w", "serve_dfRate_l",
    "return_win_pct_w", "return_win_pct_l",
    "break_pts_converted_w", "break_pts_converted_l",
    "tiebreak_win_pct_w", "tiebreak_win_pct_l",
    "serve_point_prob_w", "serve_point_prob_l",
    # Surface-adjusted opponent-quality-weighted player ratings
    "surface_serve_strength_w", "surface_serve_strength_l",
    "surface_return_strength_w", "surface_return_strength_l",
    "surface_strength_reliability_w", "surface_strength_reliability_l",
    "surface_strength_matches_w", "surface_strength_matches_l",
    # H2H
    "h2h_wins_w", "h2h_wins_l",
    "h2h_surface_w", "h2h_surface_l", "h2h_last3_w", "h2h_last3_l",
    # Fatigue (extension)
    "days_since_last_w", "days_since_last_l",
    "matches_14d_w",     "matches_14d_l",
    # Momentum / streak (extension)
    "streak_w", "streak_l",
    "rank_change_52w_w", "rank_change_52w_l",
    "momentum_w", "momentum_l",
    "days_consecutive_w", "days_consecutive_l",
    "minutes_7d_w", "minutes_7d_l",
    "previous_week_depth_w", "previous_week_depth_l",
    "qualifier_w", "qualifier_l",
    "travel_km_w", "travel_km_l", "timezone_shift_w", "timezone_shift_l",
    # Frontier/model feature differences
    "serve_point_diff", "return_win_diff", "tiebreak_win_diff",
    "surface_serve_strength_diff", "surface_return_strength_diff",
    "surface_strength_reliability_diff",
    "h2h_surface_diff", "h2h_last3_diff", "days_consecutive_diff",
    "round_number", "rank_change_52w_diff", "momentum_diff", "fatigue_diff",
    "travel_km_diff", "timezone_shift_diff", "minutes_7d_diff",
    "previous_week_depth_diff", "qualifier_diff", "ranking_mismatch",
    "surface_speed", "handedness_matchup",
    # Market
    "mkt_prob_w",
    "mkt_prob_diff",   # signed diff; 0 when odds unavailable
    # Raw odds (kept for reference / model calibration)
    "B365W_open", "B365L_open", "market_odds_stage", "market_odds_source",
    "kaggle_source_match_id", "B365W", "B365L", "PSW", "PSL", "AvgW", "AvgL",
    # Result (label for training — winner is always player_w by convention)
    "score", "winner_name",
]


# ── Main ──────────────────────────────────────────────────────────────────────

def build_features(
    write_csv: bool = False,
    allow_untimestamped_closing_odds: bool = False,
) -> pd.DataFrame:
    os.makedirs(OUT_DIR, exist_ok=True)

    # ── Load all TML data (for ELO seeding from 1968)
    raw = _load_tml_all()
    raw = _clean(raw)

    # ── Load odds for 2020–2025 and merge in
    odds_file = os.path.join(TML_DIR, "atp_2020_2025_with_odds.csv")
    if os.path.exists(odds_file):
        odds = pd.read_csv(odds_file, low_memory=False)
        odds_cols = ["B365W", "B365L", "PSW", "PSL", "AvgW", "AvgL",
                     "MaxW", "MaxL", "BFEW", "BFEL"]
        odds_cols = [c for c in odds_cols if c in odds.columns]
        odds["tourney_date_dt"] = pd.to_datetime(
            odds["tourney_date"].astype(str), format="%Y%m%d", errors="coerce"
        )
        # Use tourney_id + match_num as join key if available, else date+names
        merge_keys = ["tourney_id", "match_num"]
        odds_sub = odds[merge_keys + odds_cols].drop_duplicates(subset=merge_keys)
        raw = raw.merge(odds_sub, on=merge_keys, how="left")
        print(f"Odds merged: {raw['B365W'].notna().sum():,}/{len(raw):,} rows with Bet365 odds")
    else:
        print(f"[warn] {odds_file} not found — odds columns will be absent")
        for c in ["B365W", "B365L", "PSW", "PSL", "AvgW", "AvgL"]:
            raw[c] = np.nan

    raw = _merge_kaggle_opening_odds(raw)

    # ── Compute all features on the full chronological sequence
    df = _compute_elo(raw)
    df = _rolling_serve(df)
    df = _surface_adjusted_serve_strength(df)
    df = _surface_win_rate(df)
    df = _h2h(df)
    df = _rank_features(df)
    df = _market_features(
        df,
        allow_untimestamped_closing_odds=allow_untimestamped_closing_odds,
    )
    df = _encode(df)
    df = _diff_features(df)
    df = _fatigue(df)
    df = _momentum(df)
    df = _advanced_context(df)

    # ── Filter to 2020+
    df = df[df["tourney_date"] >= TRAIN_START].reset_index(drop=True)
    print(f"After filtering to 2020+: {len(df):,} rows")

    # ── Select output columns (only those present)
    out_cols = [c for c in OUTPUT_COLS if c in df.columns]
    # Deduplicate in case winner_name appears twice
    seen, deduped = set(), []
    for c in out_cols:
        if c not in seen:
            deduped.append(c)
            seen.add(c)
    out = df[deduped].copy()

    # Coerce columns that may arrive as strings from raw CSVs
    str_to_numeric = [
        "winner_rank", "loser_rank",
        "winner_age",  "loser_age",
        "winner_ht",   "loser_ht",
    ]
    for col in str_to_numeric:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    # ── Write
    out.to_parquet(OUT_PARQUET, index=False)
    print(f"Written: {OUT_PARQUET}  ({len(out):,} rows × {len(out.columns)} cols)")

    if write_csv:
        out.to_csv(OUT_CSV, index=False)
        print(f"Written: {OUT_CSV}")

    return out


def prepare_training_data(
    feature_df: pd.DataFrame,
    feature_cols: list[str] | None = None,
    test_year: int = 2025,
) -> tuple:
    """
    Split into train / test and produce a balanced label set.

    Because every row has the winner as 'player W', we randomly flip 50% of
    rows (negate all diffs) so the model cannot learn a positional bias.

    Parameters
    ----------
    feature_df  : output of build_features()
    feature_cols: columns to include in X (defaults to FEATURE_COLS)
    test_year   : first year held out as test set (default 2025)

    Returns
    -------
    X_train, y_train, X_test, y_test, train_df, test_df
    """
    if feature_cols is None:
        feature_cols = FEATURE_COLS

    # Drop rows missing any feature column
    valid = feature_df.dropna(subset=feature_cols)
    train_df = valid[valid["tourney_date"].dt.year <  test_year].copy()
    test_df  = valid[valid["tourney_date"].dt.year >= test_year].copy()

    def create_balanced(df: pd.DataFrame):
        rng   = np.random.default_rng(42)
        flips = rng.random(len(df)) < 0.5       # True  → keep winner-first  (y=1)
        rows  = df[feature_cols].to_numpy(dtype=float)
        direction = np.array(
            [1.0 if column in UNSIGNED_FEATURE_COLS else -1.0 for column in feature_cols]
        )
        X = rows.copy()
        X[~flips] = rows[~flips] * direction
        y     = flips.astype(int)
        return X, y

    X_train, y_train = create_balanced(train_df)
    X_test,  y_test  = create_balanced(test_df)

    print(
        f"Training set : {X_train.shape[0]:,} rows (before {test_year})\n"
        f"Test set     : {X_test.shape[0]:,} rows ({test_year} onward)\n"
        f"Features     : {feature_cols}"
    )
    return X_train, y_train, X_test, y_test, train_df, test_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build tennis feature matrix from TML data.")
    parser.add_argument("--csv", action="store_true", help="Also write CSV output")
    parser.add_argument(
        "--allow-untimestamped-closing-odds",
        action="store_true",
        help="Legacy comparison only: use historical odds without an opening timestamp",
    )
    args = parser.parse_args()
    feat = build_features(
        write_csv=args.csv,
        allow_untimestamped_closing_odds=args.allow_untimestamped_closing_odds,
    )
    print("\nSample (last 5 rows):")
    sample_cols = ["tourney_date", "tourney_name", "surface",
                   "winner_name", "loser_name",
                   "elo_pre_w", "elo_pre_l", "rank_diff", "mkt_prob_w"]
    print(feat[[c for c in sample_cols if c in feat.columns]].tail().to_string())
