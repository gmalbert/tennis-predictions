# Current-model backtest audit (2026)

## Verdict

The prediction backlog contains 613 completed 2026 matches oriented to the actual winner. The current probability assigned at least 50% to the winner in 77.49% of rows, with Brier 0.1787 and log loss 0.5395. That is useful predictive signal, but all 613 rows lack market probability/odds, so there is no market comparison, CLV, or ROI. The orientation also means AUC cannot be computed from this file alone, and the audit cannot prove that probabilities were frozen before play without a timestamp/version field.

## Changes justified by the result

1. Persist both player orientations or a canonical player-A target, plus prediction time and model version.
2. Compare against surface-adjusted Elo and de-vigged closing prices. Report favorite/underdog, tour, surface, round, and ranking-gap calibration.
3. Use expanding-window training with tournament gaps and player-aware leakage tests. Calibrate on a later slice.
4. Capture real selection/closing odds; ranking 77.5% winners is not synonymous with finding value.

## Betting strategy decision

- **Match winner:** promising but paper-only without prices.
- **Set/game handicaps and totals:** need best-of format and set-score distributions.
- **Correct score/aces/double faults:** require player-opponent and surface-conditioned count models.
- **Live betting:** separate point-state model and latency audit.
- **Parlays:** account for shared-player/tournament correlation.
- **Staking:** flat research stakes; fractional Kelly only after calibration and CLV evidence.

## Release gate

At least 2,000 timestamped forecasts, market-relative log loss/Brier, positive CLV over 500+ liquid-market bets, and stable results across ATP/WTA, surface, odds bucket, and tournament level.
