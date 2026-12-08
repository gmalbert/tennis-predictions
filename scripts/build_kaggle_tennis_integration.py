"""Build normalized TennisExplorer contracts and the TML opening-odds overlay."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import pandas as pd

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from kaggle_tennis_data import RAW_DATASET, TML_ODDS, load_source
from tennis_analytics.kaggle_integration import (
    build_canonical_matches,
    build_opening_odds_overlay,
    build_player_aliases,
    build_price_observations,
    link_matches_to_tml,
    write_integration_outputs,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Normalize the Kaggle TennisExplorer dataset and link it to TML"
    )
    parser.add_argument("--raw", type=Path, default=RAW_DATASET)
    parser.add_argument("--tml", type=Path, default=TML_ODDS)
    parser.add_argument("--output-dir", type=Path, default=Path("data_files/kaggle_tennis"))
    parser.add_argument(
        "--overlay",
        type=Path,
        default=Path("data_files/kaggle_tennis_opening_odds.parquet"),
    )
    args = parser.parse_args()

    started = perf_counter()
    source = load_source(args.raw)
    print(f"Loaded {len(source):,} source rows in {perf_counter() - started:.1f}s", flush=True)
    tml = pd.read_csv(args.tml, low_memory=False)
    stage = perf_counter()
    aliases = build_player_aliases(source, tml)
    print(f"Built {len(aliases):,} aliases in {perf_counter() - stage:.1f}s", flush=True)
    stage = perf_counter()
    matches = build_canonical_matches(source, aliases)
    print(f"Built {len(matches):,} matches in {perf_counter() - stage:.1f}s", flush=True)
    stage = perf_counter()
    prices = build_price_observations(source, matches)
    print(f"Built {len(prices):,} price rows in {perf_counter() - stage:.1f}s", flush=True)
    stage = perf_counter()
    links = link_matches_to_tml(source, aliases, tml)
    print(f"Built {len(links):,} TML links in {perf_counter() - stage:.1f}s", flush=True)
    overlay = build_opening_odds_overlay(source, links)
    stage = perf_counter()
    report = write_integration_outputs(
        matches, aliases, prices, links, overlay, args.output_dir, args.overlay
    )
    print(f"Wrote outputs in {perf_counter() - stage:.1f}s", flush=True)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
