import pandas as pd

from join_tml_odds import build_player_alias_table, canonical_name_key, join_odds_to_tml


def test_name_aliases_cover_tml_and_oddsharvester_formats():
    assert canonical_name_key("Alejandro Tabilo") == "tabilo_a"
    assert canonical_name_key("Tabilo A.") == "tabilo_a"
    assert canonical_name_key("Tirante T. A.") == "tirante_t"
    assert canonical_name_key("Dong E./Lagaev N.") is None


def test_join_matches_result_and_preserves_bookmaker_rows():
    odds = pd.DataFrame(
        [
            {
                "kickoff": "2026-07-17 15:00:00 UTC",
                "home_player": "Tabilo A.",
                "away_player": "Tirante T. A.",
                "bookmaker": "Bookie",
                "home_odds": 1.72,
                "away_odds": 2.0,
            },
            {
                "kickoff": "2026-07-17 15:00:00 UTC",
                "home_player": "Tabilo A.",
                "away_player": "Tirante T. A.",
                "bookmaker": "OtherBookie",
                "home_odds": 1.74,
                "away_odds": 2.0,
            },
        ]
    )
    tml = pd.DataFrame(
        [
            {
                "tourney_date": 20260717,
                "tourney_name": "Bastad",
                "surface": "Clay",
                "tourney_level": "A",
                "winner_id": "TABI",
                "loser_id": "TIRA",
                "winner_name": "Alejandro Tabilo",
                "loser_name": "Thiago Agustin Tirante",
                "score": "W/O",
            }
        ]
    )
    joined = join_odds_to_tml(odds, tml)
    assert len(joined) == 2
    assert set(joined["join_status"]) == {"matched_result"}
    assert set(joined["winner_id"]) == {"TABI"}
    assert set(joined["bookmaker"]) == {"Bookie", "OtherBookie"}


def test_alias_table_marks_collisions_ambiguous():
    frame = pd.DataFrame(
        [
            {"winner_name": "Alex Lee", "winner_id": "P1", "loser_name": "Other Player", "loser_id": "P2"},
            {"winner_name": "Andrew Lee", "winner_id": "P3", "loser_name": "Other Player", "loser_id": "P2"},
        ]
    )
    table = build_player_alias_table([frame])
    assert set(table.loc[table["alias"] == "lee_a", "resolution"]) == {"ambiguous"}
