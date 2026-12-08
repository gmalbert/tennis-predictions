from oddsharvester_adapter import normalize_records


def test_normalize_nested_match_winner_record():
    rows = normalize_records(
        [
            {
                "home_team": "A",
                "away_team": "B",
                "markets": [
                    {
                        "market": "match_winner",
                        "bookmaker": "Bookie",
                        "outcomes": [{"odds": "1.80"}, {"odds": 2.05}],
                    }
                ],
            }
        ],
        scraped_at="2026-07-21T12:00:00Z",
    )
    assert rows == [
        {
            "source": "oddsportal",
            "scraped_at": "2026-07-21T12:00:00Z",
            "match_url": None,
            "sport": "tennis",
            "league": None,
            "kickoff": None,
            "home_player": "A",
            "away_player": "B",
            "market": "match_winner",
            "bookmaker": "Bookie",
            "home_odds": 1.8,
            "away_odds": 2.05,
        }
    ]


def test_normalize_flat_export_falls_back_to_best_price():
    row = normalize_records(
        [{"home_team": "A", "away_team": "B", "home_odds": "1.9", "away_odds": "1.95"}]
    )[0]
    assert row["bookmaker"] == "best"
    assert row["home_odds"] == 1.9
    assert row["away_odds"] == 1.95


def test_normalize_actual_oddsharvester_match_winner_schema():
    row = normalize_records(
        [
            {
                "scraped_date": "2026-07-21 21:01:04 UTC",
                "match_date": "2026-07-21 22:05:00 UTC",
                "home_team": "A",
                "away_team": "B",
                "league_name": "ITF Men - Singles",
                "match_winner_market": [
                    {"player_1": "11.00", "player_2": "1.02", "bookmaker_name": "DraftKings"}
                ],
            }
        ]
    )[0]
    assert row["league"] == "ITF Men - Singles"
    assert row["sport"] == "tennis"
    assert row["bookmaker"] == "DraftKings"
    assert row["home_odds"] == 11.0
    assert row["away_odds"] == 1.02
