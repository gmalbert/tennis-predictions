# Tennis Predictions — GitHub Copilot Instructions

## Project Overview

**App name:** Tennis Predictions
**Purpose:** React dashboard predicting ATP/WTA match outcomes and surfacing betting value.
**Entry point:** `web/src/main.jsx`. Start the local dashboard with `npm run dev --prefix web` after generating the snapshot.
**Part of:** Betting Oracle suite

---

## Tech Stack

| Layer | Technology |
|---|---|
| UI | React and Plotly, built by Vite and served by Cloudflare |
| ML | scikit-learn (match winner probability) |
| Data | pandas, Parquet feature store, tennis-data.co.uk |
| Odds | The Odds API, flashscore |
| Config | GitHub Actions repository secrets or local `.env` |
| Build tooling | Python 3.13 and Node.js 24 |

---

## File Conventions

### Key files
- `web/src/main.jsx` — dashboard entry point and tab navigation.
- `scripts/export_web_snapshot.py` — static data and model export.
- `predict.py` — model loading and prediction logic.
- `features.py` — feature engineering for match predictions.
- `fetch_today_odds.py` — capture today's Flashscore odds.
- `ingest_tennis_data_co_uk.py` — ingest historical ATP/WTA match data.
- `scraper_atp.py` — ATP tour data scraper.
- `web/src/ui.jsx` — shared dashboard controls and Betting Oracle footer.
- `scripts/export_best_bets.py` — exports `data_files/best_bets_today.json` for Sports Picks Grid.

### Data files
- `data_files/features_2020_present.parquet` — pre-computed feature store (all matches 2020+)
- `data_files/tennis_predictor.pkl` — trained scikit-learn model
- `data_files/logo.png` — app logo
- `data_files/best_bets_today.json` — unified schema for Sports Picks Grid aggregator

---

## Tennis Domain Knowledge

### Player stats (key features)
- Recent win rate (last 10, last 20 matches)
- Surface-specific win rates (hard, clay, grass, indoor)
- Head-to-head record
- Recent form (last 5 matches)
- Serve/return stats from ATP/WTA API

### Bet types
- `moneyline` — match winner
- `set_spread` — handicap sets
- `total_sets` — over/under total sets played

### Surface encoding
- `0` = hard, `1` = clay, `2` = grass, `3` = indoor hard

---

## Coding Conventions

- Reuse the shared table and chart components in `web/src/ui.jsx`.
- Fetch provider data in the daily workflow and read the published snapshots in the browser.
- `DATA_DIR = "data_files"` — reference all files relative to this
- Wrap model loading and prediction in try/except
- Store API keys in GitHub Actions secrets or the gitignored `.env` file.
- Guard against missing feature columns before calling model predict

---

## Export for Sports Picks Grid

`scripts/export_best_bets.py` loads today's matches with odds, runs predictions, and writes `data_files/best_bets_today.json`.

Run: `python scripts/export_best_bets.py`
