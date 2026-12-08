"""Run the reproducible Kaggle tennis data audit and research experiments."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kaggle_tennis_data import (  # noqa: E402
    RAW_DATASET,
    TML_ODDS,
    add_leakage_safe_elo,
    load_source,
    profile_source,
    run_model_experiments,
    run_secondary_market_experiments,
    validate_tml_overlap,
)


def _clean_json(value):
    if isinstance(value, dict):
        return {key: _clean_json(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean_json(item) for item in value]
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def _metric_line(label: str, metrics: dict) -> str:
    if not metrics or not metrics.get("rows"):
        return f"| {label} | 0 | n.a. | n.a. | n.a. | n.a. |"
    return (
        f"| {label} | {metrics['rows']:,} | {metrics['accuracy']:.3f} | "
        f"{metrics['auc']:.3f} | {metrics['brier']:.4f} | {metrics['log_loss']:.4f} |"
    )


def render_markdown(report: dict) -> str:
    profile = report["profile"]
    overlap = report["tml_overlap"]
    tour_text = ", ".join(f"{key}: {value:,}" for key, value in profile["tour_rows"].items())
    tier_text = ", ".join(f"{key}: {value:,}" for key, value in profile["tier_rows"].items())
    yearly_text = ", ".join(
        f"{year}: {rate:.1%}" for year, rate in overlap["match_rate_by_year"].items()
    )
    lines = [
        "# Kaggle tennis dataset audit",
        "",
        "**Source:** [Tennis Results and Betting Odds (2014–2025)]"
        "(https://www.kaggle.com/datasets/alimoh89/tennis-results-and-betting-odds-20142025)",
        "",
        "## Data quality and coverage",
        "",
        f"- Rows: {profile['rows']:,}; completed: {profile['completed_rows']:,}.",
        f"- Tours: {tour_text}.",
        f"- Inferred tiers: {tier_text}.",
        f"- Exact duplicates: {profile['exact_duplicate_rows']:,}; duplicate source match IDs: "
        f"{profile['duplicate_match_ids']:,}.",
        f"- Invalid populated Bet365 moneylines (price <= 1): "
        f"{profile['invalid_bet365_moneyline_rows']:,}.",
        "",
        "## TML overlap validation",
        "",
        f"- Matched {overlap['matched_rows']:,} of {overlap['tml_rows']:,} ATP rows "
        f"({overlap['match_rate']:.1%}).",
        f"- Surface agreement: {overlap.get('surface_match_rate', math.nan):.1%}.",
        f"- Reconstructed total-games agreement: "
        f"{overlap.get('score_games_match_rate', math.nan):.1%}.",
        f"- Median/P95 match-date offset from TML tournament date: "
        f"{overlap.get('date_delta_days', {}).get('median', math.nan):.0f}/"
        f"{overlap.get('date_delta_days', {}).get('p95', math.nan):.0f} days.",
        f"- Median/P95 absolute Bet365 price difference: "
        f"{overlap.get('bet365_absolute_difference', {}).get('median', math.nan):.3f}/"
        f"{overlap.get('bet365_absolute_difference', {}).get('p95', math.nan):.3f}.",
        f"- Match rate by TML season: {yearly_text}.",
        "",
        "## Chronological 2025 experiments",
        "",
        "Models train through 2023, calibrate on 2024, and test only on 2025.",
        "",
        "| Experiment | Rows | Accuracy | AUC | Brier | Log loss |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for tour, experiments in report["model_experiments"].items():
        for name, metrics in experiments.items():
            lines.append(_metric_line(f"{tour}: {name}", metrics))
    for name, metrics in report["secondary_markets_2025"].items():
        lines.append(_metric_line(name, metrics))
    lines.extend([
        "",
        "## Interpretation",
        "",
        "- Compare main-history and all-history Elo on the same main-tour test rows to measure "
        "whether Challenger/ITF history improves cold-start ratings.",
        "- Opening and closing bookmaker probabilities are de-vigged proportionally. Closing "
        "prices are evaluation baselines, not deployable pre-close features.",
        "- Handicap and totals opening prices use the dataset's single stored line. If the line "
        "moved between open and close, the opening-price result is not a fully timestamped backtest.",
        "- The handicap and totals research models also use that single stored line. Treat their "
        "metrics as feasibility evidence, not deployable opening-time performance, until opening "
        "lines are supplied.",
        "- Production integration should retain the source IDs and keep ATP and WTA rating states separate.",
        "",
    ])
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=RAW_DATASET)
    parser.add_argument("--tml", type=Path, default=TML_ODDS)
    parser.add_argument(
        "--json-output", type=Path, default=Path("data_files/kaggle_tennis_audit.json")
    )
    parser.add_argument(
        "--markdown-output", type=Path, default=Path("docs/KAGGLE_TENNIS_DATA_AUDIT_2026.md")
    )
    args = parser.parse_args()

    source = load_source(args.source)
    features = add_leakage_safe_elo(source)
    report = _clean_json({
        "source": str(args.source),
        "profile": profile_source(source),
        "tml_overlap": validate_tml_overlap(source, args.tml),
        "model_experiments": run_model_experiments(features),
        "secondary_markets_2025": run_secondary_market_experiments(source, features),
    })

    args.json_output.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_output.parent.mkdir(parents=True, exist_ok=True)
    args.json_output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    args.markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
