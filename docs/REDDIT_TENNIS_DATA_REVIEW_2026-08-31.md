# Reddit tennis-data suggestion: feasibility review

**Post reviewed:** [r/algobetting — “What tennis data actually matters most for a …”](https://www.reddit.com/r/algobetting/comments/1w2gpsj/what_tennis_data_actually_matters_most_for_a/)

**Date:** 2026-08-31

## Reply assessed

The first reply recommended prioritising **surface-adjusted serve and return strength**, **opponent quality**, and **recent form**; it advised using point-by-point data only after compressing it into stable features rather than supplying raw events to the model.

That is a sound recommendation. It is directionally consistent with good pre-match modelling practice: the features must be known before the match, stable enough to generalise beyond one opponent or one noisy performance, and evaluated in chronological out-of-sample tests. The project already has useful versions of all three proposed feature families, but surface adjustment and opponent-quality weighting can be made materially better from data already on disk. The reply's warning against raw point sequences is also correct for this model: raw events are variable-length, coverage is incomplete, and their principal signal is in-play rather than pre-match.

## What the model already has

The current pipeline is already materially richer than a results-only model. `features.py` builds leakage-safe pre-match features from TennisMyLife (TML) historical data and historical odds. The training vector currently includes:

| Signal family | Available now | Caveat |
|---|---|---|
| Player strength | Overall, surface, and combined Elo; ranking and rank trend | Elo is results based; it does not quantify uncertainty after inactivity. |
| Recent performance | Rolling form, momentum, surface win rate, H2H and surface-H2H | H2H should remain small-weight because samples are usually tiny. |
| Serve/return quality | Rolling first-serve-in, first/second-serve points won, ace/DF rates, return-points-won, break-point and tiebreak measures; derived serve-point probability | These are match aggregates, not point, rally, or shot-location data. |
| Physical / schedule load | Rest days, matches in 14 days, consecutive days, estimated minutes in last 7 days, prior-week depth, qualifier flag | Match duration is estimated from score, not the `minutes` field or a point log. |
| Match context | Surface, round, best-of, handedness, age/height, a surface-speed proxy | The “speed” value is a surface-class baseline adjusted by the two players’ serve profile; it is **not** a measured court-speed index. |
| Market | Historical bookmaker implied probability; live fixture odds | 2026 historical odds are not yet available in the annual source; market coverage is incomplete for qualifying/Challenger rows. |

Two field names can overstate current coverage: `travel_km_*` and `timezone_shift_*` are intentionally populated with `0.0`, because the source has no tournament-coordinate/schedule feed. They are schema placeholders, not real travel features.

## Where new information could add value

The table below assesses the reply's proposals and adjacent signals. A signal merits implementation only if it is available before the match, covers the intended tours, can be joined reliably, and improves an out-of-time evaluation beyond the existing model and market baseline.

| If the reply suggests… | Incremental value vs. current model | Can we obtain it? | Recommended decision |
|---|---|---|---|
| Better serve/return splits, including hold/break rates, by surface | Moderate. Current rolling aggregate stats are a useful base; service-game and return-game rates can be more stable and compatible with a point-score model. | Yes from existing TML serve totals. No new supplier is required. | **High priority.** Derive rolling, surface-shrunk hold/return-point estimates and test them. |
| Opponent-quality-adjusted serve and return strength | High. The current rolling serve features average past matches equally; strong results against weak returners/servers and weak results against elite opponents should not carry identical information. | Yes. Opponent pre-match overall/surface Elo is already computed chronologically in the same TML history. | **Highest priority.** Compute opponent-Elo-weighted, surface-specific rolling service/return-point estimates with sample counts and shrinkage to tour/surface baselines. |
| Actual prior-match duration, workload, rest, qualifying, or tournament progression | Moderate, especially across consecutive tournament weeks. | Mostly yes: TML schema documents a `minutes` column, plus dates/rounds/entry status. | **High priority.** Replace score-derived minutes where populated; keep the estimate only as fallback. |
| Travel, time zones, altitude, indoor/outdoor, or a tournament-level court-speed rating | Plausible but currently absent. Their impact is contextual and should interact with player style rather than enter as a universal linear effect. | Tournament locations can be curated and geocoded; indoor exists in TML. Tennis Abstract publishes a surface-speed proxy, but it is not an official measured court property. Weather requires a historical forecast/archive source keyed to scheduled venue/time. | **Medium priority.** Build a versioned tournament metadata table first; do not use the existing neutral travel fields as though they were observations. |
| Injury, illness, retirement, or return-from-layoff information | Potentially high around genuine absences, but sparse/noisy and prone to hindsight leakage. | No reliable structured source is wired in. Public news/manual labels are incomplete; paid feeds may improve coverage. Inactivity and rating uncertainty are available proxies. | **Start with a layoff / uncertainty feature.** Do not train on retrospective news labels without a timestamped historical archive. |
| Point-by-point sequences, clutch/pressure splits, or live momentum | High for an **in-play** model, limited direct value for a pre-match winner model unless converted into stable historical player features. | Open point-by-point and charting data exist, but coverage is selective; a comprehensive live feed is normally commercial. | **Separate workstream.** Do not mix in-play observations with the pre-match training target. |
| Rally length, shot direction, winners/unforced errors, net play, or serve speed | Potentially useful as player-style interactions with court conditions, but sample coverage and non-commercial licensing are limiting. | The Tennis Abstract Match Charting Project is crowdsourced, selective, and CC BY-NC-SA. | **Research only** unless the app is demonstrably non-commercial and coverage is adequate. Avoid filling unobserved matches with a biased “missing” category. |
| Head-to-head | Already present: overall, same-surface, and last-three-match differences. | Already available. | **No new ingestion.** Regularize/shrink it strongly; avoid treating a 1–0 H2H as a durable matchup effect. |
| Bookmaker odds / line movement | The market is already a powerful baseline. The opportunity is in timestamped opening/selection/closing prices and de-vigging, not merely adding another current quote. | Partially available. Existing data has historical bookmaker prices and live fixture odds, but not a complete timestamped 2026 archive. | **High priority for value betting evaluation.** Capture immutable timestamps and closing odds before claiming accuracy or edge. |

## Recommended next work, in order

1. **Implemented — surface-adjusted, opponent-quality-weighted serve/return ratings.** `features.py` now calculates exponentially decayed service-points-won and return-points-won from completed prior matches on the same surface. Each observation is weighted by the opponent's pre-match surface Elo, then empirically shrunk for small samples; a reliability feature is retained. Rebuild the feature store and retrain before the new signal can affect production probabilities.
2. **Derive hold/break probabilities from those ratings.** Convert the smoothed point rates into service-game hold probability and opponent break probability using tennis scoring, rather than relying only on raw aggregate percentages.
3. **Use observed duration.** Add a leakage-safe `minutes` parser that prefers the TML `minutes` field, validates plausible ranges, and falls back to the current score estimate. Rebuild features and evaluate it in rolling time splits.
4. **Add uncertainty after absence.** Engineer days since match, matches played in the last 30/90 days, and Elo/rating uncertainty rather than unverified injury labels. The existing `days_since_last_*` values are a starting point.
5. **Treat point-by-point data as a feature factory, not model input.** If coverage is sufficient, aggregate only past points into dated player-level features: first/second-serve point rates, return rate, hold/break rate, tiebreak/pressure performance with minimum-sample shrinkage, and (where available) rally-length/style splits. Never use points from the target match in a pre-match prediction.
6. **Fix evaluation before expanding the feature set.** Use date-based walk-forward folds, an Elo-only baseline, a market-only/de-vigged baseline, probability calibration, and—where bets are the objective—timestamped closing-line value and ROI. The current audit explicitly warns that the 2026 backlog lacks market odds and does not prove forecasts were frozen pre-match.

## Data-source notes

- [Tennis Abstract Match Charting Project](https://github.com/JeffSackmann/tennis_MatchChartingProject) offers crowdsourced shot-by-shot data under **CC BY-NC-SA 4.0**. It is useful for research/feature prototyping but not a full-tour production feed.
- [Jeff Sackmann point-by-point data](https://github.com/JeffSackmann/tennis_pointbypoint) provides sequential point sequences for many professional matches; inspect coverage by tour and season before treating missingness as meaningful.
- Existing TML data has match-level serve statistics and a documented `minutes` field; it is the lowest-friction source for the first two recommendations.
- Any weather, injury, or odds-history vendor must be assessed for historical timestamp availability, coverage by ATP/WTA/Challenger/ITF, terms, cost, and redistribution rights before integration.

## Acceptance rule

For each candidate, add it only if a frozen, chronological backtest shows a consistent improvement in out-of-sample log loss and Brier score versus the current model; for betting use, also require improvement against a de-vigged market baseline and positive closing-line value. Report results by tour, surface, tournament level, odds bucket, and availability/missingness cohort. A single aggregate accuracy increase is not enough.

## Repository evidence

- `features.py`: implemented feature vector and current neutral travel/time-zone placeholders.
- `docs/02_data_acquisition.md`: TML schema/source coverage and odds limitations.
- `docs/CURRENT_MODEL_BACKTEST_AUDIT_2026.md`: current evaluation limitations and release gates.
- `docs/NEXT_FEATURES.md`: existing plan to add rating uncertainty via Glicko-2.
