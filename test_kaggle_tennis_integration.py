import pandas as pd
import pytest

from features import _market_features, _merge_kaggle_opening_odds
from tennis_analytics.kaggle_integration import (
    build_canonical_matches,
    build_opening_odds_overlay,
    build_player_aliases,
    build_price_observations,
    link_matches_to_tml,
    validate_integration,
)


def _source() -> pd.DataFrame:
    frame = pd.DataFrame([{
        "source_match_id": "te:1",
        "match_datetime": pd.Timestamp("2025-01-08 12:00:00"),
        "match_day": pd.Timestamp("2025-01-08"),
        "tour": "ATP", "tournament": "Test Open", "tournament_year": 2025,
        "tier": "main", "round": "R32", "surface": "indoors",
        "surface_key": "indoors", "match_format": 3, "completed": 1,
        "comment": "completed", "player_a_id": "te:winner", "player_b_id": "te:loser",
        "player_a": "Winner Name", "player_b": "Loser Name", "total_games": 20,
        "total_sets_a": 2, "total_sets_b": 0,
        "bet365_odds_a": 1.50, "bet365_odds_b": 2.70,
        "bet365_odds_a_opening": 1.60, "bet365_odds_b_opening": 2.50,
        "bet365_odds_handicap_a": 1.90, "bet365_odds_handicap_b": 1.90,
        "bet365_odds_handicap_a_opening": 1.95,
        "bet365_odds_handicap_b_opening": 1.85, "bet365_handicap": -3.5,
        "bet365_odds_over": 1.91, "bet365_odds_under": 1.89,
        "bet365_odds_over_opening": 1.90, "bet365_odds_under_opening": 1.90,
        "bet365_total_games_line": 22.5,
    }])
    for prefix in ("Betfair", "Ladbrokes", "Unibet"):
        for suffix in ("", "_opening"):
            frame[f"{prefix}_odds_a{suffix}"] = float("nan")
            frame[f"{prefix}_odds_b{suffix}"] = float("nan")
    for prefix in ("Ladbrokes", "Unibet"):
        for name in (
            "odds_handicap_a", "odds_handicap_b", "odds_over", "odds_under"
        ):
            frame[f"{prefix}_{name}"] = float("nan")
            frame[f"{prefix}_{name}_opening"] = float("nan")
        frame[f"{prefix}_handicap"] = float("nan")
        frame[f"{prefix}_total_games_line"] = float("nan")
    return frame


def _tml() -> pd.DataFrame:
    return pd.DataFrame([{
        "tourney_id": "2025-TEST", "match_num": 1.0, "tourney_date": 20250106,
        "tourney_name": "Test Open", "surface": "Hard", "winner_id": "W1",
        "loser_id": "L1", "winner_name": "Winner Name", "loser_name": "Loser Name",
        "score": "6-4 6-4",
    }])


def test_normalized_contracts_and_link_are_canonical_and_leakage_safe():
    source, tml = _source(), _tml()
    aliases = build_player_aliases(source, tml)
    matches = build_canonical_matches(source, aliases)
    prices = build_price_observations(source, matches)
    links = link_matches_to_tml(source, aliases, tml)
    overlay = build_opening_odds_overlay(source, links)

    assert set(aliases["resolution"]) == {"resolved"}
    assert matches.loc[0, "surface"] == "Hard"
    assert bool(matches.loc[0, "indoor"])
    assert links.loc[0, "date_delta_days"] == 2
    assert links.loc[0, "link_confidence"] == "high"
    assert overlay.loc[0, "B365W_open"] == 1.60
    assert overlay.loc[0, "market_odds_stage"] == "opening"

    closing = prices[prices["price_stage"].eq("closing")]
    assert not closing["usable_pre_match"].any()
    opening_handicap = prices[
        prices["price_stage"].eq("opening") & prices["market"].eq("handicap_games")
    ]
    assert not opening_handicap["line_available"].any()
    assert not opening_handicap["usable_pre_match"].any()
    assert opening_handicap["reference_line_available"].all()
    assert opening_handicap["usable_research"].all()
    assert set(opening_handicap["line_semantics"]) == {"unverified_source_line"}
    report = validate_integration(matches, aliases, prices, links, overlay)
    assert report["closing_prices_allowed_as_features"] is False


def test_unique_surname_initial_resolves_safe_spelling_variant():
    source = _source()
    source.loc[0, "player_a"] = "Aleksandr Shevchenko"
    tml = _tml()
    tml.loc[0, "winner_name"] = "Alexander Shevchenko"
    aliases = build_player_aliases(source, tml)
    winner = aliases[aliases["source_player_id"].eq("te:winner")].iloc[0]
    assert winner["resolution"] == "resolved"
    assert winner["match_method"] == "unique_surname_initial"


def test_opening_overlay_does_not_require_match_number():
    source, tml = _source(), _tml()
    tml.loc[0, "match_num"] = float("nan")
    aliases = build_player_aliases(source, tml)
    links = link_matches_to_tml(source, aliases, tml)
    overlay = build_opening_odds_overlay(source, links)
    assert len(overlay) == 1
    assert pd.isna(overlay.loc[0, "tml_match_num"])


def test_invalid_two_way_price_is_excluded():
    source, tml = _source(), _tml()
    source.loc[0, "bet365_odds_a_opening"] = 1.0
    aliases = build_player_aliases(source, tml)
    matches = build_canonical_matches(source, aliases)
    prices = build_price_observations(source, matches)
    bad = prices[
        prices["bookmaker"].eq("bet365")
        & prices["market"].eq("moneyline")
        & prices["price_stage"].eq("opening")
    ]
    assert bad.empty


def test_feature_market_policy_ignores_closing_odds_by_default():
    frame = pd.DataFrame([{
        "B365W_open": float("nan"), "B365L_open": float("nan"),
        "B365W": 1.5, "B365L": 2.7, "PSW": 1.6, "PSL": 2.5,
        "AvgW": 1.55, "AvgL": 2.6, "market_odds_source": None,
    }])
    safe = _market_features(frame)
    legacy = _market_features(frame, allow_untimestamped_closing_odds=True)
    assert pd.isna(safe.loc[0, "mkt_prob_w"])
    assert safe.loc[0, "mkt_prob_diff"] == 0.0
    assert legacy.loc[0, "market_odds_stage"] == "untimestamped"
    assert pd.notna(legacy.loc[0, "mkt_prob_w"])


def test_feature_overlay_rejects_non_opening_stage(tmp_path, monkeypatch):
    overlay = pd.DataFrame([{
        "tml_tourney_id": "2025-TEST", "tml_match_num": 1.0,
        "tml_winner_id": "W1", "tml_loser_id": "L1",
        "B365W_open": 1.6, "B365L_open": 2.5,
        "market_odds_stage": "closing", "market_odds_source": "bad",
    }])
    path = tmp_path / "overlay.parquet"
    monkeypatch.setattr(pd, "read_parquet", lambda _: overlay)
    matches = pd.DataFrame([{
        "tourney_id": "2025-TEST", "match_num": 1.0,
        "winner_id": "W1", "loser_id": "L1",
    }])
    path.touch()
    with pytest.raises(ValueError, match="opening prices only"):
        _merge_kaggle_opening_odds(matches, str(path))


def test_feature_overlay_joins_by_players_when_match_number_is_missing(tmp_path, monkeypatch):
    overlay = pd.DataFrame([{
        "tml_tourney_id": "2025-TEST", "tml_match_num": float("nan"),
        "tml_winner_id": "W1", "tml_loser_id": "L1",
        "source_match_id": "te:1", "B365W_open": 1.6, "B365L_open": 2.5,
        "market_odds_stage": "opening",
        "market_odds_source": "kaggle_tennisexplorer_bet365",
    }])
    path = tmp_path / "overlay.parquet"
    monkeypatch.setattr(pd, "read_parquet", lambda _: overlay)
    matches = pd.DataFrame([{
        "tourney_id": "2025-TEST", "match_num": float("nan"),
        "winner_id": "W1", "loser_id": "L1",
    }])
    path.touch()
    joined = _merge_kaggle_opening_odds(matches, str(path))
    assert joined.loc[0, "B365W_open"] == 1.6
    assert joined.loc[0, "kaggle_source_match_id"] == "te:1"
