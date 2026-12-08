# Roadmap implementation status

This file maps the five implementation source documents to the production
artifacts that satisfy them. Runtime release gates remain evidence-based: the
application stays in **paper-only** mode until forecast volume, market-relative
performance, CLV, and segment-stability thresholds are actually met.

## Six-month feature roadmap

| Area | Implemented evidence |
|---|---|
| Tournament hub, weekly draws, surface badges, seed/model mismatch, result tracking | `TournamentHub` in `web/src/roadmap.jsx`, schedule and status snapshots from `scripts/export_web_snapshot.py` |
| Player profiles, ranking history, surface splits, specialist badges, recent/tournament history | `tennis_analytics.analytics.player_profile`, Player Analysis tabs |
| Surface-filtered H2H | `h2h_comparison`, Player Analysis H2H selector and meetings table |
| Value finder and DraftKings preference | `tennis_analytics.market.find_value_bets`, Betting Lab sportsbook selection |
| Surface arbitrage | `flag_surface_arbitrage`, Betting Lab surface delta and flag |
| Set handicaps / straight sets | `tennis_analytics.scoring.match_distribution`, Betting Lab exact scoring |
| Grand Slam Monte Carlo and projected paths | `tennis_analytics.simulation`, Tournament Hub (2–128 entrants, up to 10,000 simulations) |
| Fatigue, energy, surface speed, champion profile | `fatigue_snapshot`, `estimate_surface_speed`, `historical_champion_profile` |
| Rankings, rising stars, race, tour accuracy | Intelligence tab and segmented model metadata |
| Monday preview/newsletter, favorable-draw alerts | `scripts/generate_weekly_preview.py`, `.github/workflows/weekly_preview.yml` |
| Nightly ingestion and odds refresh | `.github/workflows/update_data.yml` |

## Twelve-month roadmap

1. ATP/WTA Sackmann ingestion: `tennis_analytics.ingestion.fetch_sackmann_matches`.
2. Serve/return/pressure features: `features._rolling_serve` and
   `ingestion.build_serve_features`.
3. Draw difficulty: `analytics.draw_difficulty`.
4. Live odds polling: `fetch_odds_api.poll_live_tennis_odds`.
5. Surface/round/tier H2H store: `ingestion.build_h2h_database`.
6. Independent surface Elo: `features._compute_elo` and `EloRatingSystem`.
7. Injury/retirement risk: `analytics.retirement_risk` and participation scenarios.
8. Tournament outright model: `modeling.OutrightModel` plus Monte Carlo outrights.
9. Exact set markets: `scoring.set_score_distribution`.
10. Paper bet and CLV ledger: `market.BetTracker`.
11. Race to Finals: `analytics.race_to_finals`.
12. Grand Slam form book: `analytics.grand_slam_formbook` and Intelligence UI.
13. Surface-switch targets: `analytics.surface_switch_targets`.
14. Upset detector: `analytics.flag_upsets`.
15. Veteran trajectory dashboard: `analytics.career_retirement_dashboard`.
16. Weekly automated preview: weekly workflow and report generator.
17. Live set-end webhook: `live_score_webhook.py` and `reports.LiveScoreWebhook`.
18. Exponentially weighted momentum: `analytics.compute_momentum` and feature store.
19. Value newsletter: `reports.value_newsletter` and SMTP delivery.
20. Side-by-side player comparison: Intelligence comparison surface.
21. Full bracket simulator: `simulation.simulate_draw`.
22. Court-speed adjustment: feature-store `surface_speed` plus point-model input.

## Frontier blueprint

- Exact point/game/set/match state machine, best-of formats, and tiebreak variants:
  `tennis_analytics.scoring`.
- Serve/return matchup with surface speed, ball, altitude, weather, fatigue,
  state, handedness, and shot tolerance: `tennis_analytics.point_model`.
- Hierarchical qualifier/junior/ITF priors: `point_model.hierarchical_profile`.
- Travel, time-zone, recent minutes, rest, previous-week depth, and qualifier
  fields: `features._advanced_context` (neutral fallbacks when a source omits
  geography).
- Completion-conditional and unconditional probabilities: participation
  scenario functions and Betting Lab.
- Canonical identity, reviewable aliases, status semantics, timestamped
  schedules/status/prices/forecasts: `tennis_analytics.data_contract`.
- Time-aligned price/model snapshots, reliability badges, and abstention:
  `ObservationStore.aligned_forecasts_and_prices`, `abstention_reason`.
- Tournament-forward validation, player cold starts, market baseline,
  retirement calibration, live latency, and release gates:
  `tennis_analytics.validation` and serialized training metadata.

## Model enhancement plan and 2026 audit

- Four surface specialists plus meta-classifier: `modeling.SurfaceSpecificEnsemble`.
- Surface H2H and last-three encoding, stage/fatigue, serve/return/pressure,
  ranking momentum and mismatch discount: the 29-column `FEATURE_COLS` contract.
- Later tournament isotonic calibration: `IsotonicCalibratedModel` and `train.py`.
- Canonical player-A forecasts with prediction time/model version and both-
  orientation export: `ForecastSnapshot` and `compute_backlog.py`.
- Surface-Elo and de-vigged market baselines with favorite, tour, surface,
  round, rank-gap, format, qualifier, tier, and odds-bucket reporting: model
  artifact metadata rendered in the Model Stats/Intelligence surfaces.
- Expanding-window folds with tournament gaps and player leakage/cold-start
  audit: `validation.expanding_tournament_splits` and `train.py`.
- Correct-score, ace, and double-fault distributions: scoring and point models.
- Live state/latency, correlated parlays, flat/fractional-Kelly gates:
  validation and market modules.

## Verification record

- Full feature store: 17,266 matches × 118 columns through 2026-07-19.
- Canonical backlog: 17,266 matches; 16,605 scored rows.
- Enhanced held-out model: accuracy 66.99%, AUC 0.728, Brier 0.2117,
  log loss 0.6109.
- Market comparison currently does not clear the release gate, so the UI
  correctly reports **Paper Only**.
- Python compilation, pytest, browser model parity tests, and Playwright interaction
  are rerun before delivery; see the delivery message for the exact final pass.

## TennisExplorer/Kaggle historical odds

- Canonical match, alias, long-form price, TML-link, and opening-overlay
  contracts: `tennis_analytics.kaggle_integration`.
- Reproducible build entry point: `scripts/build_kaggle_tennis_integration.py`.
- `features.py` consumes only the validated Bet365 opening overlay by default.
  Closing and untimestamped prices require an explicit legacy-comparison flag.
- Verified full build: 17,266 feature rows, 12,137 opening-price rows, and zero
  non-opening market stages in model-ready features.
- The feature overlay joins on tournament plus ordered winner/loser IDs, so
  missing `match_num` values no longer discard valid records.
- Historical handicap/total opening prices retain the source line as an
  explicitly unverified research reference; only truly staged lines may enter
  production pre-match features.
