"""Build public, display-ready snapshots. Providers are called only with --fetch."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, timezone
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from predict import MatchPredictor, load_model
from scripts.export_static_model import export_estimator
from tennis_analytics.analytics import (
    career_retirement_dashboard, estimate_surface_speed, fatigue_snapshot, flag_upsets,
    grand_slam_formbook, historical_champion_profile, latest_player_ratings,
    player_profile, race_to_finals, rising_stars, surface_switch_targets,
)
from tennis_analytics.market import BetTracker
from tennis_analytics.validation import release_gate


DATA = Path("data_files")
MEETING_FIELDS = ["tourney_date", "tourney_name", "surface", "round", "winner_name", "loser_name", "score"]
HISTORY_FIELDS = MEETING_FIELDS + [
    "tourney_level", "elo_pre_w", "elo_pre_l", "winner_rank", "loser_rank",
    "rank_diff", "recent_win_rate_w", "recent_win_rate_l", "mkt_prob_w",
]
SURFACES = ["Hard", "Clay", "Grass", "Carpet", "Indoor Hard"]
STAT_FIELDS = {
    "First serve %": "serve_1stIn", "First serve won %": "serve_1stWon",
    "Second serve won %": "serve_2ndWon", "Return points won %": "return_win_pct",
    "Break points converted %": "break_pts_converted", "Tiebreak win %": "tiebreak_win_pct",
}
INFERENCE_FIELDS = [
    ("serve", "serve_point_prob", .62), ("return", "return_win_pct", 38.0),
    ("tiebreak", "tiebreak_win_pct", 50.0), ("momentum", "momentum", 50.0),
    ("rank_change", "rank_change_52w", 0.0), ("days", "days_consecutive", 0.0),
    ("minutes", "minutes_7d", 0.0), ("depth", "previous_week_depth", 0.0),
]
SURFACE_FIELDS = [
    ("serve", "surface_serve_strength", .62), ("return", "surface_return_strength", .38),
    ("reliability", "surface_strength_reliability", 0.0),
]


def records(frame, columns=None):
    if columns is not None:
        frame = frame[[col for col in columns if col in frame]]
    return frame.to_dict("records")


def clean(value):
    if isinstance(value, pd.DataFrame):
        return clean(records(value))
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if pd.isna(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.date().isoformat()
    if isinstance(value, (datetime, date)):
        return value.isoformat()
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(destination, value):
    payload = json.dumps(clean(value), allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    data = payload.encode("utf-8")
    if len(data) >= 25_000_000:
        raise ValueError(f"{destination.name} exceeds the static asset budget")
    destination.write_bytes(data)
    print(f"{destination.name}: {len(data):,} bytes", flush=True)


def read_json(path):
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8-sig"))
    return {}


def pair_key(first, second):
    return first.strip().casefold(), second.strip().casefold()


def probability(value):
    if value is None:
        return None
    number = float(value)
    return number / 100 if number > 1 else number


def today_feeds(fetch, historical_prices):
    from bzzoiro_api import (get_live_matches, get_rankings, get_today_matches_with_predictions,
                             get_week_matches_with_predictions)
    from live_tennis_api import get_wta_matches
    from matchstat_api import calls_used_this_month, get_today_odds

    errors = []

    def collect(label, callback, fallback):
        try:
            return callback()
        except Exception as exc:
            # Provider errors can embed request URLs and credentials.
            print(f"{label}: {type(exc).__name__}", flush=True)
            errors.append(label)
            return fallback

    if fetch:
        with ThreadPoolExecutor(max_workers=8) as executor:
            atp_future = executor.submit(collect, "Matchstat", get_today_odds, [])
            bzz_today_future = executor.submit(collect, "Bzzoiro ATP schedule", get_today_matches_with_predictions, [])
            week_future = executor.submit(collect, "Bzzoiro schedule", get_week_matches_with_predictions, [])
            wta_future = executor.submit(collect, "WTA schedule", lambda: get_wta_matches(0)[0], [])
            wta_week_future = executor.submit(collect, "WTA weekly schedule", lambda: get_wta_matches(6)[0], [])
            live_atp_future = executor.submit(collect, "ATP scores", lambda: get_live_matches("ATP"), [])
            live_wta_future = executor.submit(collect, "WTA scores", lambda: get_live_matches("WTA"), [])
            rankings_future = executor.submit(collect, "ATP rankings", lambda: get_rankings(top=200), [])
            atp, week_atp = atp_future.result(), week_future.result()
            bzz_today = bzz_today_future.result()
            wta, week_wta = wta_future.result(), wta_week_future.result()
            live_atp, live_wta, rankings = live_atp_future.result(), live_wta_future.result(), rankings_future.result()
    else:
        atp, bzz_today, week_atp, wta, week_wta, live_atp, live_wta, rankings = ([] for _ in range(8))
        # Only the official ranking snapshot has durable value when the date changes.
        cache = sorted(Path("cache/bzzoiro").glob("rankings_ATP_latest_*.json"),
                       key=lambda path: path.stat().st_mtime, reverse=True)
        if cache:
            cached = read_json(cache[0])
            if isinstance(cached, list):
                rankings = cached
            else:
                rankings = cached.get("data", [])

    today = date.today().isoformat()
    if not bzz_today:
        bzz_today = [match for match in week_atp if str(match.get("date", ""))[:10] == today]
    predictions = {pair_key(row["player1_name"], row["player2_name"]): row for row in bzz_today}
    for row in atp:
        key = pair_key(row["player1_name"] or "", row["player2_name"] or "")
        reverse = key[::-1]
        if companion := predictions.get(key) or predictions.get(reverse):
            row.update({name: value for name, value in companion.items() if name.startswith("bzz_")})
            if key not in predictions:
                row["bzz_prob_p1"], row["bzz_prob_p2"] = row.get("bzz_prob_p2"), row.get("bzz_prob_p1")
    atp = atp or bzz_today
    flashscore = {}
    if not historical_prices.empty and "date_fetched" in historical_prices:
        keyed = historical_prices[historical_prices["date_fetched"] == today]
        for row in records(keyed.dropna(subset=["p1", "p2", "p1_odds", "p2_odds"])):
            a, b = row["p1_odds"], row["p2_odds"]
            if a > 1 and b > 1:
                key = pair_key(row["p1"], row["p2"])
                overround = 1 / a + 1 / b
                if key not in flashscore or flashscore[key]["overround"] > overround:
                    flashscore[key] = {**row, "overround": overround}
    odds_payload = read_json(DATA / "odds_api_today.json")
    odds_api = {
        pair_key(row["player1"], row["player2"]): row
        for row in odds_payload.get("matches", []) if row.get("player1") and row.get("player2")
    } if odds_payload.get("date_fetched") == today else {}

    def market_index(market, key, col_a, col_b):
        if row := market.get(key):
            return row.get(col_a), row.get(col_b), row.get("bookmaker_name")
        if row := market.get(key[::-1]):
            return row.get(col_b), row.get(col_a), row.get("bookmaker_name")
        return None, None, None

    fields = ("fixture_id", "match_id", "date", "tournament", "surface", "round",
              "status", "source", "player1_name", "player2_name", "odds_p1", "odds_p2",
              "rank_p1", "rank_p2", "player1_ranking", "player2_ranking", "bookmaker",
              "sportsbook", "bzz_expected_sets", "bzz_expected_games")
    def sanitize(match):
        row = {name: match[name] for name in fields if name in match}
        status = str(row.get("status", "upcoming")).lower()
        if any(state in status for state in ("live", "progress", "playing")):
            row["status"] = "live"
        elif any(state in status for state in ("soon", "starting")):
            row["status"] = "soon"
        else:
            row["status"] = status
        for name in ("bzz_prob_p1", "bzz_prob_p2", "bzz_confidence"):
            row[name] = probability(match.get(name))
        a, b = row.get("player1_name"), row.get("player2_name")
        if a and b:
            key = pair_key(a, b)
            fs1, fs2, bookmaker = market_index(flashscore, key, "p1_odds", "p2_odds")
            oa1, oa2, _ = market_index(odds_api, key, "player1_odds", "player2_odds")
            row.update(fs_p1_odds=fs1, fs_p2_odds=fs2, fs_bookmaker=bookmaker,
                       api_p1_odds=oa1, api_p2_odds=oa2)
        return row

    def live_rows(matches):
        rows = []
        for item in matches:
            row = {key: item[key] for key in ("player1_sets", "player2_sets", "is_serving_p1",
                                              "current_game_p1", "current_game_p2") if key in item}
            for side in ("player1", "player2"):
                player = item.get(f"{side}_obj") or item.get(side)
                row[side] = player.get("name") if isinstance(player, dict) else player
            rows.append(row)
        return rows

    hub = {}
    for match in week_atp + week_wta + atp + wta:
        key = match.get("match_id") or match.get("fixture_id") or (
            str(match.get("date")), match.get("player1_name"), match.get("player2_name")
        )
        if key not in hub or match.get("status") in {"live", "completed"}:
            hub[key] = sanitize(match)
    return {
        "atp": [sanitize(row) for row in atp], "wta": [sanitize(row) for row in wta],
        "hub": list(hub.values()), "live_atp": live_rows(live_atp), "live_wta": live_rows(live_wta),
        "rankings": [{"Rank": item.get("ranking"), "Player": (item.get("player") or {}).get("name"),
                      "Country": (item.get("player") or {}).get("country", ""), "Points": item.get("points")}
                     for item in rankings if isinstance(item.get("player"), dict)],
        "matchstat_calls": calls_used_this_month(), "errors": sorted(errors), "online": fetch,
    }


def player_datasets(features, names, output):
    player_index = defaultdict(list)
    for index, row in enumerate(features[["winner_name", "loser_name"]].itertuples(index=False)):
        player_index[row.winner_name].append(index)
        player_index[row.loser_name].append(index)
    inference, fatigue = {}, {}
    profiles_dir = output / "profiles"
    profiles_dir.mkdir(exist_ok=True)
    groups = defaultdict(dict)

    def side(row, name):
        return "w" if row["winner_name"] == name else "l"

    def value(row, suffix, field, default):
        raw = row.get(f"{field}_{suffix}", default)
        return raw if pd.notna(raw) else default

    for index, name in enumerate(names):
        player_rows = features.iloc[player_index[name]]
        latest = player_rows.iloc[-1]
        suffix = side(latest, name)
        ordered = player_rows.sort_values("tourney_date")
        latest_dated = ordered.iloc[-1]
        dated_side = side(latest_dated, name)
        recent_form = ordered.tail(15)
        profile = player_profile(player_rows, name)
        profile.update(slam=grand_slam_formbook(player_rows, name), overall_elo=latest_dated[f"elo_pre_{dated_side}"],
                       last15_wins=int((recent_form["winner_name"] == name).sum()), last15_matches=len(recent_form))
        profile["recent_results"] = records(profile["recent_results"], MEETING_FIELDS)
        profile["comparison"] = {
            "Ranking": latest_dated["winner_rank" if dated_side == "w" else "loser_rank"],
            "Elo": latest_dated[f"elo_pre_{dated_side}"],
            **{label: latest_dated.get(f"{field}_{dated_side}") for label, field in STAT_FIELDS.items()},
        }
        data = {label: value(latest, suffix, field, default) for label, field, default in INFERENCE_FIELDS}
        data.update(elo=latest[f"elo_pre_{suffix}"], form=(player_rows.tail(20)["winner_name"] == name).mean(),
                    surfaces={})
        for surface, rows in player_rows.groupby("surface", sort=False):
            row = rows.iloc[-1]
            surface_side = side(row, name)
            data["surfaces"][surface.title()] = {
                "elo": row[f"elo_surf_pre_{surface_side}"],
                **{label: value(row, surface_side, field, default) for label, field, default in SURFACE_FIELDS},
            }
        profile["surface_elos"] = {surface: value for surface, value in (
            (surf, rows.iloc[-1][f"elo_surf_pre_{side(rows.iloc[-1], name)}"])
            for surf, rows in ordered.groupby("surface")
        ) if surface in SURFACES[:3]}
        shard_key = str(index // 32)
        groups[shard_key][name] = profile
        data["profile"] = shard_key
        inference[name] = data
        fatigue[name] = fatigue_snapshot(player_rows, name)
    for key, group in groups.items():
        write_json(profiles_dir / f"{key}.json", group)
    return inference, fatigue


def elo_tables(features):
    """Use the dashboard's date ordering independently of model feature ordering."""
    def latest(matches, rating, include_country=False):
        pieces = []
        for side, suffix in (("winner", "w"), ("loser", "l")):
            columns = {f"{side}_name": "player", f"{rating}_{suffix}": "elo", "tourney_date": "date"}
            if include_country:
                columns[f"{side}_ioc"] = "country"
            pieces.append(matches[list(columns)].rename(columns=columns))
        table = (pd.concat(pieces, ignore_index=True).sort_values("date")
                 .groupby("player", as_index=False).last().sort_values("elo", ascending=False))
        table["elo"] = table["elo"].round(0).astype("Int64")
        table["rank"] = np.arange(1, len(table) + 1)
        return table

    overall = latest(features, "elo_pre", "winner_ioc" in features and "loser_ioc" in features)
    surfaces = {}
    if "elo_surf_pre_w" in features and "elo_surf_pre_l" in features:
        normalized = features["surface"].str.capitalize()
        for surface in SURFACES[:4]:
            surfaces[surface] = latest(features[normalized == surface], "elo_surf_pre")
    return overall, surfaces


def matchup_counts(features):
    pairs = defaultdict(list)
    for index, row in enumerate(features[["winner_name", "loser_name"]].itertuples(index=False)):
        key = tuple(sorted((row.winner_name, row.loser_name)))
        pairs[key].append(index)
    result = defaultdict(dict)
    for (name, opponent), indices in pairs.items():
        rows = features.iloc[indices][["tourney_date", "surface", "winner_name"]].sort_values("tourney_date")
        won = rows["winner_name"] == name
        total = int(won.sum()) * 2 - len(rows)
        last = int(won.tail(3).sum()) * 2 - min(3, len(rows))
        surface_counts = {surface.title(): int(group.sum()) * 2 - len(group)
                          for surface, group in won.groupby(rows["surface"])}
        result[name][opponent] = [total, last, surface_counts]
    return result


def shard_estimator(estimator, destination, name="root"):
    if estimator["kind"] == "calibrated":
        estimator["estimator"] = shard_estimator(estimator["estimator"], destination, f"{name}-base")
    if estimator["kind"] == "ensemble":
        estimator["global"] = shard_estimator(estimator["global"], destination, f"{name}-global")
        estimator["surfaces"] = {key: shard_estimator(value, destination, f"{name}-{key}")
                                 for key, value in estimator["surfaces"].items()}
    if "trees" in estimator:
        trees = estimator.pop("trees")
        chunks = []
        for start in range(0, len(trees), 25):
            chunk = f"model-{name}-{start}.json"
            write_json(destination / chunk, trees[start:start + 25])
            chunks.append(chunk)
        estimator["tree_files"] = chunks
    return estimator


def verify_model(path, model_data, features, names):
    predictor = MatchPredictor.from_model_dict(model_data, features)
    featured = [name for name in ("Carlos Alcaraz", "Jannik Sinner", "Novak Djokovic", "Rafael Nadal") if name in names]
    featured = list(dict.fromkeys([*featured, *names[:8]]))
    cases = []
    for first, second in zip(featured, featured[1:]):
        for first, second in ((first, second), (second, first)):
            for index, surface in enumerate(SURFACES):
                market = None if index % 2 == 0 else .76
                vector = predictor.build_feature_vector(first, second, surface, market_prob_p1=market)
                cases.append({"first": first, "second": second, "surface": surface, "market": market,
                              "features": vector[0], "probability": predictor.predict_prob(first, second, surface, market_prob_p1=market)})
    write_json(path, cases)


def build(output, fetch=False, require_model=False, skip_analytics=False, keep_feeds=False, verification=None):
    output.mkdir(parents=True, exist_ok=True)
    prices_path = DATA / "flashscore_odds_history.csv"
    prices = pd.read_csv(prices_path, low_memory=False) if prices_path.exists() else pd.DataFrame()
    now = datetime.now(timezone.utc)
    if not keep_feeds or not (output / "feeds.json").is_file():
        feeds = today_feeds(fetch, prices)
        # A provider failure only shows up as one log line, which is how the
        # dead /live/ endpoint went unnoticed for weeks. Surface it as a CI
        # warning annotation so the run summary shows degraded inputs.
        if feeds.get("errors"):
            print(
                "::warning::dashboard provider errors: "
                + ", ".join(sorted(feeds["errors"]))
            )
        # Providers are queried for the server-local calendar day (date.today()
        # in matchstat_api.get_today_odds); stamp the feed with that same day so
        # browser-local "today" checks line up. CI runners are UTC, so the
        # published nightly feed keeps the previous UTC-day semantics.
        write_json(output / "feeds.json", {**feeds, "date": date.today(), "generated_at": now})
    if skip_analytics:
        return

    features = pd.read_parquet(DATA / "features_2020_present.parquet")
    features["tourney_date"] = pd.to_datetime(features["tourney_date"])
    features = features.dropna(subset=["winner_name", "loser_name"])
    models_path = DATA / "tennis_predictor.pkl"
    model_data = load_model(str(models_path)) if models_path.exists() else None
    if model_data is None and require_model:
        raise FileNotFoundError(models_path)
    names = sorted(set(features["winner_name"]).union(features["loser_name"]))
    inference, fatigue = player_datasets(features, names, output)
    elo, surface_elo = elo_tables(features)
    ratings = latest_player_ratings(features)
    stats = {key: value for key, value in (model_data or {}).items() if key not in ("model", "parquet_path")}
    tracker = BetTracker(DATA / "paper_bets.csv")
    summary = tracker.summary()
    market = stats.get("market_comparison") or {}
    gate = release_gate(timestamped_forecasts=0, liquid_market_bets=int(summary["settled"]),
                        mean_clv=None if pd.isna(summary["mean_clv"]) else summary["mean_clv"],
                        model_log_loss=market.get("model_log_loss"), market_log_loss=market.get("market_log_loss"),
                        stable_segments=False)
    write_json(output / "index.json", {
        "schema": 1, "generated_at": now, "history_start": features["tourney_date"].min(),
        "history_end": features["tourney_date"].max(), "history_count": len(features),
        "market_count": features["mkt_prob_w"].notna().sum(), "players": names,
        "rating_players": ratings["player"].tolist(), "draw_players": ratings["player"].head(128).tolist(),
        "model_available": model_data is not None, "model_name": stats.get("model_name"),
        "fatigue": {name: fatigue[name] for name in ratings["player"].head(128)},
        "speed": {surface: estimate_surface_speed(features[features["surface"] == surface])
                  for surface in SURFACES if surface != "Indoor Hard"},
        "champions": historical_champion_profile(features), "bets": summary, "release": gate,
    })
    write_json(output / "rankings.json", {"elo": elo, "surface_elo": surface_elo, "players": inference})
    write_json(output / "matchups.json", matchup_counts(features))
    write_json(output / "intelligence.json", {
        "ratings": records(ratings.head(100), ["ranking", "player", "elo", "surface", "surface_elo"]),
        "race": race_to_finals(features).head(20), "stars": rising_stars(features).head(100),
        "segments": stats.get("segment_metrics") or [],
        "upsets": records(flag_upsets(features).head(50), MEETING_FIELDS[:3] +
                          ["winner_name", "loser_name", "winner_rank", "loser_rank", "upset_magnitude"]),
        "switches": surface_switch_targets(features).head(100), "veterans": career_retirement_dashboard(features),
    })
    write_json(output / "history.json", records(features, HISTORY_FIELDS))
    write_json(output / "prices.json", {"bets": tracker.frame(), "price_history": prices.tail(100)})
    backlog_path = DATA / "prediction_backlog.parquet"
    if backlog_path.exists():
        backlog = pd.read_parquet(backlog_path)
    else:
        latest_features = features[features["tourney_date"] >= pd.Timestamp(date.today()) - pd.Timedelta(days=14)]
        backlog = (latest_features if len(latest_features) >= 10 else features.tail(200)).copy()
        if model_data:
            predictor = MatchPredictor.from_model_dict(model_data, features)
            backlog["model_prob_w"] = [
                predictor.predict_prob(row.winner_name, row.loser_name, row.surface) for row in backlog.itertuples()
            ]
    write_json(output / "backlog.json", records(backlog, MEETING_FIELDS + ["model_prob_w"]))
    write_json(output / "model-stats.json", stats)
    if model_data:
        write_json(output / "model.json", {"features": model_data["feature_names"],
                                           "estimator": shard_estimator(export_estimator(model_data["model"]), output)})
        if verification:
            verify_model(verification, model_data, features, names)
    shutil.copyfile(DATA / "logo.png", output / "logo.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("web/public/snapshot"))
    parser.add_argument("--fetch", action="store_true", help="Refresh provider feeds")
    parser.add_argument("--require-model", action="store_true", help="Fail when trained model is absent")
    parser.add_argument("--feeds-only", action="store_true", help="Refresh only the provider snapshot")
    parser.add_argument("--keep-feeds", action="store_true", help="Reuse an existing provider snapshot from this build")
    parser.add_argument("--verify-model", type=Path, help="Write Python prediction parity cases outside the public directory")
    args = parser.parse_args()
    build(args.output, args.fetch, args.require_model, args.feeds_only, args.keep_feeds, args.verify_model)

