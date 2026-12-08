# Copilot Coding Guidelines

> Status: Completed. Coding practices are clear and appropriate for this repository.
>
This document explains the coding practices that GitHub Copilot (the AI
assistant) should follow when editing or adding code in this repository.
Human developers should also review and follow these conventions.

## General Rules

- **Search before you patch.** When you modify a shared pattern,
  look for all occurrences in the repository and update them consistently.
- **Respect existing formatting.** The codebase uses 4-space indentation, single
  quotes for strings, and blank lines around top-level sections.
- **Always run `python -m py_compile file.py`** after editing a Python file to
  catch syntax errors before committing.

## UI-specific guidelines

- **Reuse dashboard components** from `web/src/ui.jsx` for tables, charts, and form controls.
- **Load data from static snapshots** through the shared snapshot loader.
- Use the Vite development server for local UI work.
- **Model Stats & betting edge:** when adding columns to the "Today's Matches" tab,
  include `Model%` and compute `Edge = Model% - Mkt%`; highlight positive edge
  cells green.  Do not compute the model when neither player has ATP main-tour
  history (use `features` dataframe to guard).

## Data pipeline guidelines

- **Only pull 2020+ matches for features.** Older years remain on disk for seeding
  but should not be loaded into `features.py` filters.
- **When you update the feature set** (add new columns or change computation logic),
  remember to retrain the model (`python train.py`) and regenerate the pickle
  before deploying; update the README and model docs accordingly.
- **Maintain separation of concerns**: data acquisition (`update_tml_data.py`),
  enrichment (`enrich_with_odds.py`), and feature engineering (`features.py`) are
  independent scripts.
- **Use the GitHub Action** to run the daily update; do not add manual cron jobs.

## Caching and Secrets

- **Never commit API keys.** Put provider keys in the gitignored `.env` for local
  pulls or in GitHub Actions repository secrets for the daily job.
- **Cache responses under `cache/`** and add `cache/` to `.gitignore` if not
  already present.  Use descriptive subdirectories (e.g. `matchstat/`).

## Documentation

- **Always update `README.md`** when new user-visible features or scripts are added.
- **Add or modify `.md` files** in the `docs/` folder rather than editing the main
  README for deep technical details.

By following these instructions, Copilot will produce consistent, maintainable
code while avoiding regressions and styling drift.
