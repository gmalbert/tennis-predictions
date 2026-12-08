# OddsHarvester prototype

This branch contains an optional adapter for [OddsHarvester](https://github.com/jordantete/OddsHarvester).
It is intentionally separate from the production odds path: it consumes an
export or invokes the `oddsharvester` CLI, then writes a provider-neutral CSV.

## Fixture test

```powershell
python oddsharvester_adapter.py --input data_files/oddsharvester_sample.json --output data_files/oddsharvester_odds_normalized.csv
python -m pytest test_oddsharvester_adapter.py
```

## Live prototype

Use a Python 3.13 environment, install OddsHarvester and its browser
separately, then run an intentionally small scrape:

```powershell
oddsharvester upcoming -s tennis -d 20260721 -m match_winner --headless -f json -o oddsportal_raw
python oddsharvester_adapter.py --input oddsportal_raw.json --output data_files/oddsharvester_odds_normalized.csv
```

The normalized output is suitable for a later name/date join to TennisMyLife.
No model features or UI behavior are changed by this adapter.

## Joining to TennisMyLife

`join_tml_odds.py` resolves OddsHarvester abbreviations to unique TML player
IDs, builds a match key from the UTC date and unordered player-ID pair, and
attaches the TML result to every bookmaker row:

```powershell
python join_tml_odds.py `
  --odds data_files/oddsharvester_bastad_match_normalized_2026.csv `
  --tml tml-data/2026.csv `
  --output data_files/oddsharvester_bastad_joined_2026.csv
```

Rows are labeled `matched_result`, `no_result_yet`, or `unresolved_player`.
Doubles rows remain unresolved until a doubles-specific identity model is
added; they are never silently matched as singles.

## Manual shadow run

The manual-only GitHub Actions workflow `OddsHarvester Shadow Snapshot` runs
the scrape, normalization, TML join, and quality report without changing the
production data-update job. It uploads raw JSON, normalized CSV, joined CSV,
the alias table, and `quality_report.json` as an Actions artifact.

The first production gate should be a 100–200-match sample with at least 95%
unique-player resolution for singles and zero silent duplicate match keys.
Only after that gate should odds-derived features be added to training.
