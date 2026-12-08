import json

import pandas as pd

from shadow_odds_pipeline import run_shadow


def test_shadow_pipeline_writes_quality_report(tmp_path):
    odds_path = tmp_path / "odds.csv"
    tml_path = tmp_path / "tml.csv"
    odds = pd.DataFrame(
        [{
            "match_url": "match-1",
            "kickoff": "2026-07-17 15:00:00 UTC",
            "home_player": "Tabilo A.",
            "away_player": "Tirante T. A.",
            "bookmaker": "Bookie",
            "home_odds": 1.72,
            "away_odds": 2.0,
        }]
    )
    tml = pd.DataFrame(
        [{
            "tourney_date": 20260717,
            "tourney_name": "Bastad",
            "surface": "Clay",
            "tourney_level": "A",
            "winner_id": "TABI",
            "loser_id": "TIRA",
            "winner_name": "Alejandro Tabilo",
            "loser_name": "Thiago Agustin Tirante",
            "score": "W/O",
        }]
    )
    odds.to_csv(odds_path, index=False)
    tml.to_csv(tml_path, index=False)
    report = run_shadow([odds_path], [tml_path], tmp_path / "out")
    assert report["status_counts"] == {"matched_result": 1}
    saved = json.loads((tmp_path / "out" / "quality_report.json").read_text())
    assert saved["matched_result_rate"] == 1.0
