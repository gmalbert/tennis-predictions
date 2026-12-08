> **AI Onboarding Guide** — See also the project docs folder for detailed architecture documentation.

# Tennis Predictions — Site Summary

## What This App Does

Comprehensive ATP/WTA tennis match prediction system. The Python pipeline uses TennisMyLife data, builds Elo ratings and surface-form features, compares candidate classifiers, and captures daily provider odds. The 11-tab React dashboard presents schedules, match predictions, rankings, and historical analytics.

## Quick Start

```bash
# 1. Activate virtual environment
.\.venv\Scripts\Activate.ps1        # Windows
source .venv/bin/activate           # macOS/Linux

# 2. (One-time or periodic) Update historical data
python update_tml_data.py           # Download current-year TennisMyLife CSV files

# 3. Build features and train model
python features.py                  # Build feature matrix from 1968+ matches
python train.py                     # Train XGBoost → tennis_predictor.pkl

# 4. Generate the static data and run the dashboard
python -m scripts.export_web_snapshot
npm ci --prefix web
npm run dev --prefix web
```

The nightly GitHub Actions workflow captures provider data and commits it to `main`; Cloudflare's connected build regenerates the static snapshots offline and publishes the dashboard.

## Tech Stack

| Layer | Technology |
|---|---|
| UI | React, Vite, and Plotly, deployed as Cloudflare static assets |
| ML | XGBoost 1.5+ classifier |
| Historical data | TennisMyLife (1968–present, MIT-licensed) |
| Live odds | Matchstat RapidAPI (500 calls/month budget) |
| Scraping | BeautifulSoup4, Playwright (headless browser) |
| Data storage | Parquet (feature matrix), PKL (model) |

## Key Files

| File | Purpose |
|---|---|
| `web/src/main.jsx` | React dashboard entry point |
| `scripts/export_web_snapshot.py` | Generates data snapshots and exports the inference model |
| `features.py` | Build feature matrix: Elo diff, surface form, H2H, rolling stats from 1968+ matches |
| `train.py` | Train XGBoost, evaluate (AUC, Brier, log loss), save to `tennis_predictor.pkl` |
| `predict.py` | Load trained model → generate live predictions for upcoming matches |
| `update_tml_data.py` | Download current-year TennisMyLife CSV files |
| `matchstat_api.py` | Matchstat RapidAPI client — live pre-match odds (500 calls/month hard limit) |
| `fetch_today_odds.py` | Fetch and cache today's live odds (per-day cache file) |
| `enrich_with_odds.py` | Merge odds with predictions, calculate market probabilities and edge |
| `scripts/export_best_bets.py` | Extract elite/strong bets → `best_bets_today.json` |

## Data Flow

1. **Historical data**: TennisMyLife CSVs (1968–present) + tennis-data.co.uk odds (xlsx) → `features.py`
2. **Feature engineering**: Elo seeding, rolling form per surface, H2H stats → `feature_matrix.parquet`
3. **Training**: `train.py` → XGBoost → `tennis_predictor.pkl`
4. **Provider snapshots** (daily): Matchstat, Flashscore, The Odds API, and schedule feeds → `scripts/export_web_snapshot.py`
5. **Edge calculation**: `enrich_with_odds.py` → model probability vs bookmaker implied probability
6. **Export**: `scripts/export_best_bets.py` → `best_bets_today.json` (consumed by sports-picks-grid)

## Environment Variables

| Variable | Purpose | Required |
|---|---|---|
| `RAPIDAPI_KEY` | Matchstat via RapidAPI — pre-match odds and ATP fixtures | Optional provider |
| `ODDS_API_KEY` | The Odds API — supplementary odds | Optional provider |
| `BZZOIRO_KEY` | Bzzoiro — fixture fallback, predictions, scores, and rankings | Optional provider |
| `LIVE_TENNIS_API_KEY` | Live Tennis API — WTA schedule | Optional provider |

## Critical API Budget Rule

**Matchstat API = 500 calls/month.** The daily job preserves the fixture cache and the usage file in `matchstat_api.py` across runs. The dashboard can show available fallback data when a provider is unavailable.

## Critical Conventions

- Feature engineering uses winner/loser perspective — randomize perspective for downstream models to prevent bias
- Name normalization between TennisMyLife, Matchstat, and tennis-data.co.uk has ~81.5% success rate — mismatches silently drop matches
- Always check whether `feature_matrix.parquet` is fresh before running predictions (the nightly action regenerates it)
- `scraper_atp.py` and `scraper_itf.py` handle data collection from Flashscore / Tennis Abstract

## Common Gotchas

- Playwright requires separate browser install: `playwright install chromium`
- If Matchstat API returns 429 (rate exceeded), the per-day cache prevents repeated calls in the same day, but the monthly cap will still be hit if not monitored
- ELO ratings are basic (no rating deviation / volatility); new players and returning-from-injury players may have stale ratings
- `ingest_tennis_data_co_uk.py` downloads xlsx files from tennis-data.co.uk — these have historical odds for calibration, not live odds
