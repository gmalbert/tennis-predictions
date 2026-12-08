import math

import pytest

from kaggle_tennis_data import (
    devig_two_way,
    infer_tier,
    match_source_id,
    normalize_text,
    player_source_id,
    score_total_games,
)


def test_normalize_text_handles_accents_and_punctuation():
    assert normalize_text("Roberto Bautista-Agut") == "robertobautistaagut"
    assert normalize_text("João Sousa") == "joaosousa"


def test_source_ids_are_stable():
    assert player_source_id(
        "https://www.tennisexplorer.com/player/raonic-f147b", "Milos Raonic"
    ) == "te:raonic-f147b"
    assert match_source_id(
        "https://www.tennisexplorer.com/match-detail/?id=1261311&timezone=%2B9"
    ) == "te:1261311"


@pytest.mark.parametrize(
    ("tour", "tournament", "expected"),
    [
        ("ATP", "Saint Brieuc challenger", "challenger"),
        ("WTA", "Prague 4 ITF", "itf"),
        ("ATP", "Wimbledon", "main"),
    ],
)
def test_infer_tier(tour, tournament, expected):
    assert infer_tier(tour, tournament) == expected


def test_devig_two_way_and_invalid_prices():
    probability = devig_two_way(2.0, 2.0)
    assert probability == pytest.approx(0.5)
    assert math.isnan(devig_two_way(1.0, 2.0))


def test_score_total_games_ignores_tiebreak_points():
    assert score_total_games("6-4 6-7(4) 7-5") == 35
    assert math.isnan(score_total_games("W/O"))

