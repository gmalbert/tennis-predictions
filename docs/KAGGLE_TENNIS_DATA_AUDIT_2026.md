# Kaggle tennis dataset audit

**Source:** [Tennis Results and Betting Odds (2014–2025)](https://www.kaggle.com/datasets/alimoh89/tennis-results-and-betting-odds-20142025)

## Data quality and coverage

- Rows: 300,059; completed: 288,040.
- Tours: WTA: 209,077, ATP: 90,982.
- Inferred tiers: itf: 175,288, main: 63,698, challenger: 61,073.
- Exact duplicates: 0; duplicate source match IDs: 0.
- Invalid populated Bet365 moneylines (price <= 1): 1,934.

## TML overlap validation

- Matched 12,375 of 16,134 ATP rows (76.7%).
- Surface agreement: 99.8%.
- Reconstructed total-games agreement: 99.9%.
- Median/P95 match-date offset from TML tournament date: 3/7 days.
- Median/P95 absolute Bet365 price difference: 0.000/0.050.
- Match rate by TML season: 2020: 72.0%, 2021: 83.4%, 2022: 76.6%, 2023: 76.3%, 2024: 79.8%, 2025: 69.9%.

## Chronological 2025 experiments

Models train through 2023, calibrate on 2024, and test only on 2025.

| Experiment | Rows | Accuracy | AUC | Brier | Log loss |
| --- | ---: | ---: | ---: | ---: | ---: |
| ATP: main_tour_2025_main_history_elo | 2,296 | 0.622 | 0.683 | 0.2237 | 0.6380 |
| ATP: main_tour_2025_all_history_elo | 2,296 | 0.642 | 0.697 | 0.2201 | 0.6412 |
| ATP: all_tiers_2025_all_history_elo | 8,406 | 0.622 | 0.672 | 0.2273 | 0.6486 |
| ATP: all_tiers_2025_elo_plus_bet365_open | 8,260 | 0.652 | 0.708 | 0.2177 | 0.6283 |
| ATP: all_tiers_2025_bet365_open | 8,260 | 0.650 | 0.708 | 0.2170 | 0.6224 |
| ATP: all_tiers_2025_bet365_close | 8,257 | 0.660 | 0.720 | 0.2133 | 0.6138 |
| WTA: main_tour_2025_main_history_elo | 3,743 | 0.639 | 0.693 | 0.2220 | 0.6404 |
| WTA: main_tour_2025_all_history_elo | 3,743 | 0.659 | 0.721 | 0.2128 | 0.6249 |
| WTA: all_tiers_2025_all_history_elo | 20,495 | 0.683 | 0.753 | 0.2015 | 0.5902 |
| WTA: all_tiers_2025_elo_plus_bet365_open | 16,809 | 0.719 | 0.796 | 0.1840 | 0.5442 |
| WTA: all_tiers_2025_bet365_open | 16,809 | 0.716 | 0.794 | 0.1855 | 0.5494 |
| WTA: all_tiers_2025_bet365_close | 16,804 | 0.726 | 0.802 | 0.1821 | 0.5417 |
| bet365_handicap_open | 11,143 | 0.489 | 0.483 | 0.2510 | 0.6952 |
| bet365_handicap_close | 11,143 | 0.517 | 0.525 | 0.2492 | 0.6915 |
| handicap_elo_plus_open_model | 11,143 | 0.615 | 0.686 | 0.2184 | 0.6256 |
| bet365_total_open | 11,173 | 0.496 | 0.510 | 0.2501 | 0.6933 |
| bet365_total_close | 11,173 | 0.507 | 0.525 | 0.2496 | 0.6923 |
| total_elo_plus_open_model | 11,173 | 0.528 | 0.506 | 0.2494 | 0.6943 |

## Interpretation

- Compare main-history and all-history Elo on the same main-tour test rows to measure whether Challenger/ITF history improves cold-start ratings.
- Opening and closing bookmaker probabilities are de-vigged proportionally. Closing prices are evaluation baselines, not deployable pre-close features.
- Handicap and totals opening prices use the dataset's single stored line. If the line moved between open and close, the opening-price result is not a fully timestamped backtest.
- The handicap and totals research models also use that single stored line. Treat their metrics as feasibility evidence, not deployable opening-time performance, until opening lines are supplied.
- Production integration should retain the source IDs and keep ATP and WTA rating states separate.

## Implemented integration

The production integration is implemented in
`tennis_analytics/kaggle_integration.py` and built with
`scripts/build_kaggle_tennis_integration.py`.

- Canonical matches: 300,056. Three rows with neither player URL nor usable
  fallback names are quarantined because both sides collapse to the same ID.
- Reviewable source aliases: 11,747; 698 resolve automatically to a unique TML
  ID and one alias remains ambiguous.
- Long-form price observations: 2,440,119, keyed by match, bookmaker, market,
  and explicit `opening`/`closing` stage.
- Prices marked usable pre-match: 821,535. Closing prices are never eligible.
  All 2,440,119 observations remain research-usable.
- The 398,662 opening handicap/total observations retain the source's single
  line as `unverified_source_line`; they are not mislabeled as timestamped
  opening lines.
- TML links: 12,343, including 11,488 high-confidence links.
- Overall TML overlap is 76.5%; standard 250/500/Masters/Grand Slam/other tour
  events link at 85.2%. Nonstandard Davis Cup/team/finals categories account
  for 1,654 of the 3,791 unmatched TML rows.
- Bet365 opening overlay: 12,135 unique
  `(tourney_id, winner_id, loser_id)` rows. This key does not depend on
  `match_num` and preserves matches whose TML match number is absent.
- Full feature build: 17,266 rows, 12,137 opening market probabilities, and no
  non-opening market stage in the model-ready output.

The normalized bulk outputs live under `data_files/kaggle_tennis/` and are
ignored because they are reproducible third-party derivatives. The compact
`data_files/kaggle_tennis_opening_odds.parquet` overlay is the only artifact
consumed by `features.py`.
