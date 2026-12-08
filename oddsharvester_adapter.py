"""Optional OddsHarvester bridge.

This module deliberately keeps OddsHarvester outside the core prediction path.
It accepts an OddsHarvester JSON/CSV export (or invokes the CLI), then emits a
small, stable row format that can be joined to our TennisMyLife data later.

Examples
--------
    python oddsharvester_adapter.py --input data_files/oddsharvester_sample.json
    python oddsharvester_adapter.py --run upcoming --date 20260721 --output data_files/oddsp_portal_odds.csv

The second form requires ``oddsharvester`` and its Playwright browser to be
installed separately. No scraping occurs during import or unit testing.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


NORMALIZED_COLUMNS = [
    "source",
    "scraped_at",
    "match_url",
    "sport",
    "league",
    "kickoff",
    "home_player",
    "away_player",
    "market",
    "bookmaker",
    "home_odds",
    "away_odds",
]


def _as_float(value: Any) -> float | None:
    try:
        if value in (None, "", "-"):
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _first(record: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        value = record.get(key)
        if value not in (None, ""):
            return value
    return None


def _load_records(path: Path) -> list[dict[str, Any]]:
    if path.suffix.lower() == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as handle:
            return list(csv.DictReader(handle))

    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        for key in ("matches", "results", "data", "records"):
            if isinstance(payload.get(key), list):
                payload = payload[key]
                break
    if not isinstance(payload, list) or not all(isinstance(row, dict) for row in payload):
        raise ValueError(f"Expected a JSON list of match records in {path}")
    return payload


def _iter_market_rows(record: dict[str, Any]) -> Iterable[tuple[str, str, Any, Any]]:
    """Yield market/bookmaker/home/away values across known export shapes."""
    actual_market = record.get("match_winner_market")
    if isinstance(actual_market, dict):
        actual_market = [actual_market]
    if isinstance(actual_market, list):
        for market in actual_market:
            if isinstance(market, dict):
                yield (
                    "match_winner",
                    str(_first(market, "bookmaker_name", "bookmaker", "bookie") or "best"),
                    _first(market, "player_1", "home_odds", "odds_home"),
                    _first(market, "player_2", "away_odds", "odds_away"),
                )
        return

    markets = record.get("markets") or record.get("odds")
    if isinstance(markets, dict):
        markets = [markets]

    if isinstance(markets, list):
        for market in markets:
            if not isinstance(market, dict):
                continue
            market_name = str(_first(market, "market", "name", "market_name") or "match_winner")
            bookmaker = str(_first(market, "bookmaker", "bookmaker_name", "bookie") or "best")
            outcomes = market.get("outcomes")
            if isinstance(outcomes, list) and len(outcomes) >= 2:
                yield market_name, bookmaker, outcomes[0].get("odds"), outcomes[1].get("odds")
            else:
                yield market_name, bookmaker, _first(market, "home_odds", "odds_home"), _first(
                    market, "away_odds", "odds_away"
                )
        return

    # Flat CSV/export fallback.
    yield (
        str(_first(record, "market", "market_name") or "match_winner"),
        str(_first(record, "bookmaker", "bookmaker_name", "bookie") or "best"),
        _first(record, "home_odds", "odds_home", "odds_1"),
        _first(record, "away_odds", "odds_away", "odds_2"),
    )


def normalize_records(records: Iterable[dict[str, Any]], scraped_at: str | None = None) -> list[dict[str, Any]]:
    """Normalize OddsHarvester records into our provider-neutral odds schema."""
    default_scraped_at = scraped_at or datetime.now(timezone.utc).isoformat()
    rows: list[dict[str, Any]] = []
    for record in records:
        for market, bookmaker, home_odds, away_odds in _iter_market_rows(record):
            rows.append(
                {
                    "source": "oddsportal",
                    "scraped_at": _first(record, "scraped_at", "scraped_at_utc", "scraped_date") or default_scraped_at,
                    "match_url": _first(record, "match_url", "match_link", "url"),
                    "sport": _first(record, "sport") or "tennis",
                    "league": _first(record, "league", "league_name"),
                    "kickoff": _first(record, "kickoff", "date", "match_date"),
                    "home_player": _first(record, "home_team", "home_player", "player1"),
                    "away_player": _first(record, "away_team", "away_player", "player2"),
                    "market": market,
                    "bookmaker": bookmaker,
                    "home_odds": _as_float(home_odds),
                    "away_odds": _as_float(away_odds),
                }
            )
    return rows


def run_oddsharvester(args: list[str]) -> list[dict[str, Any]]:
    command = ["oddsharvester", *args, "--format", "json", "--headless"]
    completed = subprocess.run(command, check=True, capture_output=True, text=True)
    try:
        payload = json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError("OddsHarvester did not return JSON on stdout") from exc
    return _load_payload(payload)


def _load_payload(payload: Any) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("matches", "results", "data", "records"):
            if isinstance(payload.get(key), list):
                return payload[key]
    raise ValueError("OddsHarvester output must be a JSON list or contain a records list")


def write_csv(rows: list[dict[str, Any]], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=NORMALIZED_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Normalize optional OddsHarvester output for tennis-predictions")
    parser.add_argument("--input", type=Path, help="Existing OddsHarvester JSON or CSV export")
    parser.add_argument("--run", nargs=argparse.REMAINDER, help="Arguments passed to the oddsharvester CLI")
    parser.add_argument("--output", type=Path, default=Path("data_files/oddsharvester_odds_normalized.csv"))
    args = parser.parse_args()
    if bool(args.input) == bool(args.run):
        parser.error("provide exactly one of --input or --run")

    records = _load_records(args.input) if args.input else run_oddsharvester(args.run or [])
    rows = normalize_records(records)
    write_csv(rows, args.output)
    print(f"Normalized {len(rows)} odds rows -> {args.output}")


if __name__ == "__main__":
    main()
