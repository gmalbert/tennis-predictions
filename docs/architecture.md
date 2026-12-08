# Tennis Predictions — Architecture

## Overview
React dashboard predicting ATP/WTA match outcomes and surfacing betting value. GitHub Actions collects provider data and trains the match model nightly, committing the artifacts to `main`; Cloudflare's connected build regenerates the static snapshots offline and serves the published build.

## Data Flow
```
TennisMyLife match history and tennis-data.co.uk odds
        ↓
update_tml_data.py and ingest_tennis_data_co_uk.py
        ↓
features.py → data_files/features_2020_present.parquet
        ↓
train.py → data_files/tennis_predictor.pkl
        ↓
export_web_snapshot.py ← daily schedule and odds snapshot + prediction backlog
        ↓
Vite build → web/dist → Cloudflare static assets
        ↓
web/src/main.jsx loads snapshots and runs interactive calculations in the browser
```

## ML Model
- **Algorithm**: scikit-learn classifier (match winner probability, 0–1)
- **Feature store**: `data_files/features_2020_present.parquet`
- **Artifact**: `data_files/tennis_predictor.pkl`
- **Surface encoding**: 0=hard, 1=clay, 2=grass, 3=indoor hard

### Key Features
| Feature | Description |
|---------|-------------|
| `win_rate_l10`, `win_rate_l20` | Recent win rate (last 10/20 matches) |
| `surface_win_rate_{surface}` | Surface-specific win rates |
| `h2h_record` | Head-to-head record vs opponent |
| `form_l5` | Last 5 match form points |
| `serve_stats`, `return_stats` | ATP/WTA serve/return averages |

## API Integrations
| Source | Purpose | Key |
|--------|---------|-----|
| tennis-data.co.uk | Historical ATP/WTA CSVs | None (public) |
| The Odds API | ATP/WTA betting odds | `ODDS_API_KEY` |
| ATP/WTA API | Live serve/return stats | None (scraper) |

## Key Components
- `web/src/main.jsx` — React entry point and dashboard navigation
- `scripts/export_web_snapshot.py` — build-time data and model export
- `predict.py` — model loading and prediction logic
- `features.py` — feature engineering from parquet store
- `fetch_today_odds.py` and `fetch_odds_api.py` — daily provider odds snapshots
- `ingest_tennis_data_co_uk.py` — ingest historical match data
- `scraper_atp.py` — ATP tour data scraper
- `web/src/ui.jsx` — shared dashboard components and footer
- `scripts/export_best_bets.py` — exports `best_bets_today.json`

## Edge Calculation
- `edge` = model implied probability - market implied probability
- EV_THRESHOLD: flag when edge > 3%

## Storage
- `data_files/features_2020_present.parquet` — feature store (all matches 2020+)
- `data_files/tennis_predictor.pkl` — trained model
- `data_files/logo.png` — app logo
- `data_files/best_bets_today.json` — unified Sports Picks Grid schema
