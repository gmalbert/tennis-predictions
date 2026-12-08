# Frontier Enhancement Blueprint

Existing docs cover acquisition, surfaces, feature/model plans, scheduling, multiple odds prototypes, calibration, and a shadow pipeline. These additions focus on point structure, surface evolution, retirement risk, and identity/timestamp rigor.

## Point-to-match generative model

Estimate serve-point probability by player, opponent return, surface speed, ball/altitude, fatigue, and state. Convert it through exact tennis scoring to game/set/match distributions; include best-of format and tiebreak rules.

```python
def hold_probability(p):
    pre_deuce = p**4 * (1 + 4*(1-p) + 10*(1-p)**2)
    deuce = 20 * p**3 * (1-p)**3
    return pre_deuce + deuce * (p*p / (1 - 2*p*(1-p)))
```

Validate numerical stability near 0/1 and use a state-machine implementation for production rule variants.

## New features

- Latent tournament surface speed inferred from aces, serve points, rally proxies, ball, altitude, and weather.
- Serve/return matchup interactions by handedness and shot tolerance.
- Travel, time-zone, consecutive-match minutes, rest, and previous-week depth.
- Retirement/medical-timeout competing-risk model; publish conditional-on-completion and unconditional probabilities separately.
- Hierarchical priors for qualifiers, juniors, ITF players, and surface switches.

## Data contract and UI

Unify player IDs across TML, ATP/WTA, ITF, Flashscore, and bookmakers with reviewable aliases. Store every schedule, status, and price observation with `observed_at`; preserve walkover/retirement semantics.

- Match state simulator and exact scoring explanation.
- Surface-speed and fatigue cards.
- Scenario probabilities for uncertain participation.
- Price history with model snapshots aligned in time.
- Coverage/reliability badges per tour and source.

## Gates

Use tournament-forward and player-cold-start validation. Report log loss, calibration, CLV, retirement-hazard calibration, and performance by tour, surface, gender, format, ranking depth, and qualifier status. Require a market baseline and an abstention policy for identity conflicts or stale odds.
