# Tennis Predictions — 12-Month Feature Roadmap

> Generated: 2026-07-31 | Horizon: August 2026 – July 2027

---

## Q1 (Aug–Oct 2026) — Data Foundation

### Feature 1 — ATP/WTA Stats API Integration (Jeff Sackmann Data)

Ingest Jeff Sackmann's tennis_atp and tennis_wta GitHub datasets for complete
historical match data, surface-specific records, and head-to-head history.

```python
# scrapers/sackmann_atp.py
import pandas as pd, requests
from pathlib import Path
from io import StringIO

SACKMANN_BASE = "https://raw.githubusercontent.com/JeffSackmann/tennis_atp/master"
DATA_DIR = Path("data_files")

def fetch_atp_matches(year: int) -> pd.DataFrame:
    url = f"{SACKMANN_BASE}/atp_matches_{year}.csv"
    resp = requests.get(url, timeout=20)
    df = pd.read_csv(StringIO(resp.text))
    df.to_parquet(DATA_DIR / f"atp_matches_{year}.parquet", index=False)
    return df

def build_player_surface_features(df: pd.DataFrame, player: str) -> dict:
    """Win rate, avg ranking beaten, surface-specific record."""
    player_matches = df[(df["winner_name"] == player) | (df["loser_name"] == player)]
    features = {}
    for surface in ["Hard", "Clay", "Grass"]:
        s_matches = player_matches[player_matches["surface"] == surface]
        wins = (s_matches["winner_name"] == player).sum()
        total = len(s_matches)
        features[f"win_pct_{surface.lower()}"] = wins / max(total, 1)
        features[f"games_{surface.lower()}"] = total
    return features
```

### Feature 2 — Serve Statistics Model

Build features from serve stats: ace rate, double fault rate, first serve %,
1st serve win %, 2nd serve win %. Critical for total games predictions.

```python
# features.py (add serve features)
def build_serve_features(matches: pd.DataFrame, player: str, n: int = 10) -> dict:
    recent = (
        matches[(matches["winner_name"] == player) | (matches["loser_name"] == player)]
        .sort_values("tourney_date", ascending=False)
        .head(n)
    )
    def stat(col_w, col_l):
        vals = [r[col_w] if r["winner_name"] == player else r[col_l]
                for _, r in recent.iterrows()
                if pd.notna(r.get(col_w)) and pd.notna(r.get(col_l))]
        return sum(vals) / len(vals) if vals else None

    return {
        "ace_rate": stat("w_ace", "l_ace"),
        "df_rate": stat("w_df", "l_df"),
        "first_serve_pct": stat("w_svpt", "l_svpt"),
        "first_serve_win_pct": stat("w_1stWon", "l_1stWon"),
        "second_serve_win_pct": stat("w_2ndWon", "l_2ndWon"),
        "break_points_saved_pct": stat("w_bpSaved", "l_bpSaved"),
    }
```

### Feature 3 — Tournament Draw Difficulty Meter

For each player in a draw, compute their projected difficulty: path to final,
seedings in section, historical H2H with likely opponents.

```python
# utils/draw_difficulty.py
import pandas as pd, numpy as np

def compute_draw_difficulty(draw: pd.DataFrame, player: str,
                              rankings: pd.DataFrame) -> float:
    """Score draw difficulty based on seed quality in player's half."""
    player_section = draw[draw["player_section"] == draw.loc[
        draw["player"] == player, "player_section"
    ].values[0]]
    opponent_avg_rank = player_section[player_section["player"] != player].merge(
        rankings, on="player", how="left"
    )["ranking"].mean()
    # Lower avg rank = harder draw
    return max(0, (200 - opponent_avg_rank) / 200)
```

### Feature 4 — Live Match Odds Feed

Poll live in-play odds from The Odds API during Grand Slam/Masters tournaments.
Update win probability in real-time as sets progress.

```python
# fetch_today_odds.py (live mode)
import requests, os, time

def poll_live_tennis_odds(interval: int = 120) -> None:
    while True:
        resp = requests.get(
            "https://api.the-odds-api.com/v4/sports/tennis_atp_wimbledon/odds/",
            params={"apiKey": os.environ["ODDS_API_KEY"],
                    "regions": "uk,eu", "markets": "h2h"},
            timeout=15,
        )
        data = resp.json()
        print(f"Updated {len(data)} live matches")
        time.sleep(interval)
```

### Feature 5 — Head-to-Head Database

Build comprehensive H2H records by surface, by round, and by tournament
category (Slam, Masters, 500, 250).

```python
# utils/h2h_builder.py
import pandas as pd

def build_h2h_database(matches: pd.DataFrame) -> pd.DataFrame:
    """Compute H2H record for every player pair."""
    h2h_rows = []
    for _, row in matches.iterrows():
        h2h_rows.append({"p1": row["winner_name"], "p2": row["loser_name"],
                          "surface": row["surface"], "result": 1,
                          "tourney_level": row.get("tourney_level", "A")})
    df = pd.DataFrame(h2h_rows)
    summary = (
        df.groupby(["p1", "p2", "surface"])
        .agg(wins=("result", "sum"), matches=("result", "count"))
        .reset_index()
    )
    return summary
```

---

## Q2 (Nov 2026 – Jan 2027) — Enhanced Modeling

### Feature 6 — ELO Rating System with Surface Splits

Maintain separate Elo ratings for hard, clay, and grass. Players like
Nadal should have dramatically higher clay Elo than grass Elo.

```python
# utils/surface_elo.py
import pandas as pd

def build_surface_elo(matches: pd.DataFrame) -> dict:
    """Independent Elo per surface."""
    surface_elos = {"Hard": {}, "Clay": {}, "Grass": {}}
    K = 32
    for _, m in matches.sort_values("tourney_date").iterrows():
        surface = m["surface"]
        if surface not in surface_elos:
            continue
        elo = surface_elos[surface]
        w, l = m["winner_name"], m["loser_name"]
        elo_w = elo.get(w, 1500)
        elo_l = elo.get(l, 1500)
        exp_w = 1 / (1 + 10 ** ((elo_l - elo_w) / 400))
        elo[w] = elo_w + K * (1 - exp_w)
        elo[l] = elo_l + K * (0 - (1 - exp_w))
    return surface_elos
```

### Feature 7 — Injury & Retirement Risk Predictor

Track player retirement rates during matches. Predict retirement probability
based on match load, age, and known injury history.

```python
# models/retirement_risk.py
import pandas as pd

def compute_retirement_risk(player: str, match_num_this_tournament: int,
                              days_since_last_match: int, age: float,
                              career_retirement_rate: float) -> float:
    """Estimate P(player retires during match)."""
    base = career_retirement_rate
    fatigue_mult = 1.0 + (match_num_this_tournament - 1) * 0.05
    rest_factor = max(0.8, 1.0 - days_since_last_match * 0.02)
    age_factor = 1.0 + max(0, (age - 30) * 0.03)
    return min(0.15, base * fatigue_mult * rest_factor * age_factor)
```

### Feature 8 — Tournament Winner Outright Model

Train a specific model for tournament outright winner predictions.
Features: draw difficulty, surface Elo, fatigue from prior rounds.

```python
# models/outright_model.py
import pandas as pd
from xgboost import XGBClassifier
import joblib
from pathlib import Path

OUTRIGHT_FEATURES = [
    "surface_elo", "world_ranking", "draw_difficulty",
    "days_since_last_match", "tournament_wins_this_surface",
    "h2h_win_rate_likely_opponents", "age",
    "recent_form_l5_wins_pct",
]

def train_outright_model(df: pd.DataFrame) -> None:
    X = df[OUTRIGHT_FEATURES].fillna(df[OUTRIGHT_FEATURES].median())
    y = df["won_tournament"].astype(int)
    model = XGBClassifier(n_estimators=400, max_depth=4)
    model.fit(X, y)
    joblib.dump(model, Path("data_files/outright_model.pkl"))
```

### Feature 9 — Set Betting Markets Model

Predict exact set scores (6-4, 6-3, 7-5, 6-7, etc.) using bivariate
Poisson applied to games within sets.

```python
# models/set_betting.py
import numpy as np
from scipy.stats import poisson

def predict_set_score_distribution(p1_hold_rate: float, p2_hold_rate: float) -> dict:
    """Compute probabilities for common set scores."""
    # Service hold rates determine game-by-game probabilities
    p_p1_wins_game_on_serve = p1_hold_rate
    p_p2_wins_game_on_serve = p2_hold_rate

    common_scores = ["6-0", "6-1", "6-2", "6-3", "6-4", "7-5", "7-6", "6-7"]
    probs = {}
    for score in common_scores:
        # Simplified: use binomial approximation
        g1, g2 = int(score[0]), int(score[2])
        p = _score_probability(g1, g2, p_p1_wins_game_on_serve, p_p2_wins_game_on_serve)
        probs[score] = round(p, 4)
    total = sum(probs.values())
    return {k: v / total for k, v in probs.items()}

def _score_probability(g1: int, g2: int, ph1: float, ph2: float) -> float:
    from scipy.stats import binom
    return float(binom.pmf(g1 - g2, g1, ph1) * 0.1)  # simplified
```

### Feature 10 — Bet Tracker with CLV Monitoring

Automatically track all picks, record closing odds, and compute CLV.
Alert when CLV consistently beats closing lines (model validation signal).

---

## Q3 (Feb–Apr 2027) — Dashboard & Analytics

### Feature 11 — ATP/WTA Race to Finals Tracker

Daily leaderboard showing Race to Turin/Fort Worth points. Plot each
player's trajectory and projected qualification probability.

### Feature 12 — Grand Slam Form Book

Deep historical analysis of each player's Grand Slam performance:
win rates by round (R1-R2-R3-QF-SF-F), surface, and opponent seed.

The Intelligence tab reads the player's Grand Slam results from the profiles
generated by scripts/export_web_snapshot.py.

### Feature 13 — Surface Switch Analyzer

Identify players whose ranking and performance diverge dramatically
by surface. These are key value-bet targets.

### Feature 14 — Upsets & Shock Results Detector

Flag matches where the lower-ranked player won, categorized by
upset magnitude. Track which players are serial upsetters or underperformers.

```python
# analytics/upsets.py
import pandas as pd

def flag_upsets(matches: pd.DataFrame) -> pd.DataFrame:
    """Flag matches where higher-ranked player lost."""
    m = matches.copy()
    m["ranking_diff"] = m["loser_rank"] - m["winner_rank"]
    m["is_upset"] = m["ranking_diff"] < -10  # winner was 10+ spots below loser
    m["upset_magnitude"] = m["ranking_diff"].clip(upper=0).abs()
    return m[m["is_upset"]].sort_values("upset_magnitude", ascending=False)
```

### Feature 15 — Player Retirement Risk Dashboard

Display projected career trajectories for veterans (35+). Show remaining
competitive years, recent performance decline, and retirement probability.

---

## Q4 (May–Jul 2027) — Automation & Intelligence

### Feature 16 — Weekly Automated Preview Report

GitHub Action generates ATP/WTA tournament preview every Monday
morning. Email to subscribers with top picks and odds.

### Feature 17 — Live Score Webhook

Integrate RapidAPI tennis API for live score updates. Trigger model
re-evaluation after each set ends.

### Feature 18 — Player Momentum Score

Exponentially weighted recent match outcomes. High momentum = player
in form; low momentum = slump. Adjust model predictions accordingly.

```python
# features.py (momentum)
import numpy as np, pandas as pd

def compute_momentum(player: str, matches: pd.DataFrame, n: int = 8) -> float:
    recent = (
        matches[(matches["winner_name"] == player) | (matches["loser_name"] == player)]
        .sort_values("tourney_date", ascending=False)
        .head(n)
    )
    wins = (recent["winner_name"] == player).astype(float).values
    weights = np.exp(-0.3 * np.arange(len(wins)))
    return float(np.average(wins, weights=weights)) * 100 if len(wins) > 0 else 50.0
```

### Feature 19 — Value Bet Email Newsletter

Weekly email with the 5 best-value ATP/WTA picks for upcoming tournaments.
Include model prob, market implied, edge, and brief reasoning.

### Feature 20 — Player Statistics Comparison Tool

Side-by-side stats for any two players: serve stats, return stats,
surface record, ranking progression, and H2H.

### Feature 21 — Grand Slam Bracket Simulator

For each Grand Slam, Monte Carlo simulate the entire draw 10,000 times.
Output winner, finalist, and semifinal probabilities per player.

```python
# models/slam_simulator.py
import numpy as np, pandas as pd
from collections import defaultdict

def simulate_slam_draw(
    draw: list[tuple], win_probs_fn, n_sim: int = 10_000
) -> pd.DataFrame:
    """Simulate full 128/64/32 player bracket."""
    player_wins = defaultdict(lambda: {"title": 0, "final": 0, "sf": 0, "qf": 0})
    rounds = int(np.log2(len(draw)))

    for _ in range(n_sim):
        current_round = list(draw)
        for round_num in range(rounds):
            next_round = []
            for i in range(0, len(current_round), 2):
                p1, p2 = current_round[i], current_round[i+1]
                p1_wp = win_probs_fn(p1, p2)
                winner = p1 if np.random.random() < p1_wp else p2
                loser = p2 if winner == p1 else p1
                next_round.append(winner)
                stage = {0: "qf", 1: "sf", 2: "final", 3: "title"}.get(rounds - round_num - 1)
                if stage:
                    player_wins[winner][stage] += 1
            current_round = next_round

    return pd.DataFrame([
        {"player": p, **{k: v/n_sim for k, v in vals.items()}}
        for p, vals in player_wins.items()
    ]).sort_values("title", ascending=False)
```

### Feature 22 — Court Speed Adjustment

Different hard courts play at different speeds (Wimbledon grass = fastest,
Roland Garros clay = slowest). Adjust serve model for court speed.

---

## Timeline Summary

| Quarter | Focus | Key Deliverables |
|---------|-------|-----------------|
| Q1 Aug–Oct 2026 | Data foundation | Sackmann ATP data, serve stats, draw difficulty, live odds, H2H database |
| Q2 Nov 2026–Jan 2027 | Enhanced modeling | Surface Elo, retirement risk, outright model, set betting, CLV tracker |
| Q3 Feb–Apr 2027 | Dashboard | Race to finals tracker, Slam form book, surface switch, upsets detector, retirement dashboard |
| Q4 May–Jul 2027 | Automation | Weekly preview reports, live scores, momentum score, newsletter, stats comparison, Slam simulator, court speed |
