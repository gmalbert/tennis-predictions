# tennis-predictions
Comprehensive tennis match-prediction system powered by historical data,
bookmaker odds, and machine learning. The React dashboard is served as static
files by Cloudflare. GitHub Actions fetch the feeds and prepare the data.

This repository originally took inspiration from
[LewisWJackson's tennis predictor](https://github.com/LewisWJackson/tennis-predictor),
but has evolved substantially with new data sources, caching layers, and a
modern UI.

## 📦 Key Features

- **Historical data (2020–present)** built from TennisMyLife and tennis-data.co.uk,
  with a licensed TennisExplorer/Kaggle opening-odds overlay linked by player
  identity, tournament context, surface, and a bounded date window.
- **Live pre-match odds** fetched from Matchstat RapidAPI with per-day caching
  and a 500-call/month budget guard.  
- **Full feature engineering pipeline** generating ELO, opponent-quality-weighted
  surface serve/return strength, form, H2H counts, and market probabilities.
  Built daily via GitHub Actions.
- **React decision platform** with Tournament Hub, Betting & Match-State
  Lab, player intelligence, ATP/WTA schedules, canonical forecast backlog,
  match prediction, player profiles/H2H, Elo rankings, explorer, and calibrated
  model reporting.
- **Exact tennis scoring engine** for hold, tiebreak, set, straight-set,
  best-of-3/best-of-5, and live between-set probabilities.
- **Evidence-gated betting research** with de-vigged value, surface arbitrage,
  CLV tracking, flat/Kelly gates, price history, and paper-only enforcement.
- **Automated update workflow** (`.github/workflows/update_data.yml`) downloads
  latest matches and rebuilds features, committing changes back to `main`.
- **Licensed data sources**: TennisMyLife (1968–present), tennis-data.co.uk, and
  the optional TennisExplorer/Kaggle research dataset (odds 2014–2025). Raw
  third-party research files remain outside version control.

## 🚀 Getting Started
1. Clone this repo and create a Python 3.13 venv.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. For optional provider refreshes, set `ODDS_API_KEY`, `RAPIDAPI_KEY`,
   `BZZOIRO_KEY`, and `LIVE_TENNIS_API_KEY` in your shell. The standard local build
   uses existing data files and works without provider keys.
4. Run initial data prep:
   ```bash
   python update_tml_data.py       # download current-year TML files
   # Optional licensed historical-odds integration after placing the raw CSV:
   python scripts/build_kaggle_tennis_integration.py
   python features.py              # build feature matrix (2020+)
   ```
   `features.py` uses validated opening prices only. The legacy
   `--allow-untimestamped-closing-odds` flag exists solely for controlled
   comparisons and should not be used for production training.
5. Train or update the prediction model (optional but required for model
   probabilities & betting edge shown in the UI):
   ```bash
   python train.py                # trains & saves best model; metrics printed
   ```
   The training script evaluates accuracy, AUC‑ROC, Brier score, and log
   loss; results are stored in `data_files/tennis_predictor.pkl` and
   displayed in the "Model Stats" tab of the app.
6. Export a snapshot and start the React app with Node.js 24:
   ```bash
   python -m scripts.export_web_snapshot --verify-model web/.parity.json
   npm ci --prefix web
   npm test --prefix web
   npm run dev --prefix web
   ```

   - **Tournament Hub** simulates 2–128-player draws and shows draw paths,
     fatigue, surface speed, and champion profiles.
   - **Betting Lab** shows market/model edge, exact scoring, participation
     scenarios, price history, and CLV/release evidence.
   - Cells remain blank when neither player has ATP main-tour history
     (e.g. futures/ITF events).
7. Run `npm run build --prefix web` for a portable build in `web/dist`.

## 📁 Repository Structure
```
tennis-predictions/
├── data_files/                 # intermediate and output datasets
│   ├── features_2020_present.parquet  # feature matrix used by app
│   └── *.xlsx                   # raw tennis-data.co.uk downloads
├── docs/                       # design and reference documentation
├── tml-data/                   # TennisMyLife CSVs + enriched odds
├── matchstat_api.py            # client with caching & budget tracking
├── features.py                 # feature engineering pipeline
├── kaggle_tennis_data.py       # source audit and research experiments
├── scripts/build_kaggle_tennis_integration.py  # normalized contracts + TML overlay
├── tennis_analytics/kaggle_integration.py      # identity, match, and price contracts
├── update_tml_data.py          # daily TML downloader
├── enrich_with_odds.py         # join tennis-data.co.uk odds onto TML
├── scripts/export_web_snapshot.py   # public dashboard snapshot and model export
├── web/                             # React dashboard and Cloudflare configuration
└── .github/workflows/               # data refresh and static deployment
```

## CI and Cloudflare deployment

`update_data.yml` is scheduled daily at 05:00 UTC. It refreshes provider feeds,
match history, training data, and the forecast backlog, then calls
`deploy_static.yml` with the same run's feed artifact and data revision.
Scores and schedules show the capture time. A score marked live at capture may
have changed since the snapshot. The browser derives interactive forecasts and
scoring from published assets. Pull-request builds use saved data. The weekly
preview reads the output of the daily job.

Set the repository variable `CLOUDFLARE_ACCOUNT_ID` and the repository secret
`CLOUDFLARE_API_TOKEN` with Workers Scripts Edit permission for that account.
The workflow publishes `web/dist` to the assets-only `tennis-predictions`
Cloudflare Worker on `main`. Use **Daily Data Update** on `main` for an on-demand
refresh and deployment. Configure the Cloudflare hostname or custom domain
on that Worker. Provider credentials belong in GitHub Actions secrets. The
deployment uses display-ready JSON and tree parameters served by Cloudflare.

## 📚 Documentation
See the `docs/` folder for deeper guides — data acquisition, feature
engineering, odds integration, and more.  Start with
[docs/01_roadmap.md](docs/01_roadmap.md).

---

Happy coding and may your nets be full of aces! 🎾
