"""Generate the Monday ATP/WTA preview and optionally email subscribers."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from predict import MatchPredictor, load_model
from tennis_analytics.market import devig_two_way, find_value_bets
from tennis_analytics.reports import (
    draw_alert_message,
    favorable_draw_alerts,
    send_email,
    weekly_preview_markdown,
)


DATA_DIR = Path("data_files")


def build_candidates() -> tuple[pd.DataFrame, pd.DataFrame]:
    odds_path = DATA_DIR / "odds_api_today.json"
    feature_path = DATA_DIR / "features_2020_present.parquet"
    model_path = DATA_DIR / "tennis_predictor.pkl"
    if not odds_path.exists():
        return pd.DataFrame(), pd.DataFrame()
    payload = json.loads(odds_path.read_text(encoding="utf-8"))
    matches = payload.get("matches", [])
    tournaments = pd.DataFrame([
        {
            "tournament": row.get("sport_title", row.get("tournament", "Tennis")),
            "tour": "WTA" if "wta" in str(row.get("sport_key", "")).lower() else "ATP",
            "surface": row.get("surface", "Unknown"),
        }
        for row in matches
    ]).drop_duplicates()
    if not feature_path.exists() or not model_path.exists():
        return tournaments, pd.DataFrame()
    features = pd.read_parquet(feature_path)
    predictor = MatchPredictor.from_model_dict(load_model(str(model_path)), features)
    selections = []
    for row in matches:
        p1 = row.get("player1") or row.get("home_team")
        p2 = row.get("player2") or row.get("away_team")
        odds1, odds2 = row.get("player1_odds"), row.get("player2_odds")
        if not p1 or not p2:
            continue
        try:
            odds1, odds2 = float(odds1), float(odds2)
            market1, market2 = devig_two_way(odds1, odds2)
        except (TypeError, ValueError):
            continue
        surface = row.get("surface", "Hard")
        try:
            model1 = predictor.predict_prob(p1, p2, surface, market_prob_p1=market1)
        except Exception:
            continue
        for selection, opponent, model, market, odds, other_odds in (
            (p1, p2, model1, market1, odds1, odds2),
            (p2, p1, 1 - model1, market2, odds2, odds1),
        ):
            selections.append({
                "selection": selection, "opponent": opponent, "surface": surface,
                "model_probability": model, "market_probability": market,
                "decimal_odds": odds, "opponent_decimal_odds": other_odds,
            })
    candidates = pd.DataFrame(selections)
    return tournaments, find_value_bets(candidates, min_edge=0.03) if not candidates.empty else candidates


def main() -> Path:
    parser = argparse.ArgumentParser(description="Generate weekly tennis preview")
    parser.add_argument("--output", default="data_files/weekly_preview.md")
    parser.add_argument("--send", action="store_true", help="Send with SMTP environment variables")
    args = parser.parse_args()
    tournaments, selections = build_candidates()
    report = weekly_preview_markdown(tournaments, selections)
    draw_path = DATA_DIR / "draw_probabilities.csv"
    if draw_path.exists() and not selections.empty:
        draw_probabilities = pd.read_csv(draw_path)
        value_players = selections.rename(columns={"selection": "player"})
        alerts = favorable_draw_alerts(value_players, draw_probabilities)
        report += "\n\n" + draw_alert_message(alerts)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(report, encoding="utf-8")
    if args.send:
        recipients = [value.strip() for value in os.getenv("NEWSLETTER_RECIPIENTS", "").split(",") if value.strip()]
        if not recipients:
            raise RuntimeError("NEWSLETTER_RECIPIENTS is required with --send")
        send_email(
            "Weekly Tennis Preview", report, recipients,
            smtp_host=os.environ["SMTP_HOST"],
            smtp_port=int(os.getenv("SMTP_PORT", "587")),
            username=os.getenv("SMTP_USERNAME"), password=os.getenv("SMTP_PASSWORD"),
            sender=os.getenv("SMTP_SENDER"), dry_run=False,
        )
    print(f"Weekly preview written to {output}")
    return output


if __name__ == "__main__":
    main()
