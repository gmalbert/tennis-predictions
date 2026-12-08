"""Run the opt-in OddsHarvester shadow pipeline.

This consumes normalized OddsHarvester CSV exports, writes an auditable TML
alias table, enriches every bookmaker row with TML IDs/results, and emits a
quality report. It never changes the production feature store or prediction
outputs.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from join_tml_odds import build_player_alias_table, build_player_index, join_odds_to_tml


def run_shadow(odds_paths: list[Path], tml_paths: list[Path], output_dir: Path) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)
    odds = pd.concat((pd.read_csv(path, low_memory=False) for path in odds_paths), ignore_index=True)
    tml_frames = [pd.read_csv(path, low_memory=False) for path in tml_paths]
    tml = pd.concat(tml_frames, ignore_index=True)

    aliases = build_player_alias_table(tml_frames)
    aliases.to_csv(output_dir / "tml_player_aliases.csv", index=False)
    joined = join_odds_to_tml(odds, tml)
    joined.to_csv(output_dir / "odds_tml_shadow_join.csv", index=False)

    statuses = joined["join_status"].value_counts(dropna=False).to_dict()
    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_odds_files": [str(path) for path in odds_paths],
        "input_tml_files": [str(path) for path in tml_paths],
        "odds_rows": int(len(joined)),
        "unique_matches": int(joined["match_url"].nunique()) if "match_url" in joined else int(len(joined)),
        "unique_bookmakers": int(joined["bookmaker"].nunique()) if "bookmaker" in joined else 0,
        "status_counts": {str(key): int(value) for key, value in statuses.items()},
        "matched_result_rate": float((joined["join_status"] == "matched_result").mean()) if len(joined) else 0.0,
        "player_alias_rows": int(len(aliases)),
        "ambiguous_aliases": int((aliases["resolution"] == "ambiguous").sum()) if len(aliases) else 0,
    }
    (output_dir / "quality_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the opt-in OddsHarvester shadow join")
    parser.add_argument("--odds", type=Path, nargs="+", required=True, help="Normalized OddsHarvester CSV files")
    parser.add_argument("--tml", type=Path, nargs="+", required=True, help="TennisMyLife CSV files")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    report = run_shadow(args.odds, args.tml, args.output_dir)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
