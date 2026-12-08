"""Minimal live-score webhook service for set-end model re-evaluation.

Run with ``python live_score_webhook.py --port 8765``. Providers POST JSON to
``/webhook`` with ``event_id``, ``event=set_end``, player names, surface, and
the completed-set score. Set ``LIVE_WEBHOOK_SECRET`` to require an
``Authorization: Bearer ...`` header.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd

from predict import MatchPredictor, load_model
from tennis_analytics.reports import LiveScoreWebhook
from tennis_analytics.scoring import TennisRules, match_state_probability


DATA_DIR = Path("data_files")


def build_reevaluator() -> Any:
    features = pd.read_parquet(DATA_DIR / "features_2020_present.parquet")
    model_data = load_model(str(DATA_DIR / "tennis_predictor.pkl"))
    predictor = MatchPredictor.from_model_dict(model_data, features)

    def reevaluate(payload: dict[str, Any]) -> dict[str, Any]:
        p1 = str(payload["player1"])
        p2 = str(payload["player2"])
        surface = str(payload.get("surface", "Hard"))
        best_of = int(payload.get("best_of", 3))
        p1_sets = int(payload.get("player1_sets", 0))
        p2_sets = int(payload.get("player2_sets", 0))
        pre_match = predictor.predict_prob(p1, p2, surface, best_of=best_of)
        serve1 = predictor._latest_player_value(p1, "serve_point_prob_w", "serve_point_prob_l", .62)
        serve2 = predictor._latest_player_value(p2, "serve_point_prob_w", "serve_point_prob_l", .62)
        live = match_state_probability(serve1, serve2, p1_sets, p2_sets, TennisRules(best_of=best_of))
        return {
            "player1": p1,
            "player2": p2,
            "pre_match_probability_p1": pre_match,
            "live_probability_p1": live,
            "model_version": model_data.get("model_version", "unknown"),
        }

    return reevaluate


class WebhookHandler(BaseHTTPRequestHandler):
    engine = LiveScoreWebhook(build_reevaluator())
    secret = os.getenv("LIVE_WEBHOOK_SECRET", "")

    def _json(self, status: int, payload: dict[str, Any]) -> None:
        encoded = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/health":
            self._json(200, {"status": "ok"})
        else:
            self._json(404, {"error": "not_found"})

    def do_POST(self) -> None:  # noqa: N802
        if self.path != "/webhook":
            self._json(404, {"error": "not_found"})
            return
        if self.secret and self.headers.get("Authorization") != f"Bearer {self.secret}":
            self._json(401, {"error": "unauthorized"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length))
            self._json(200, self.engine.handle(payload))
        except (KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
            self._json(400, {"error": "invalid_payload", "detail": str(exc)})
        except Exception:
            self._json(500, {"error": "reevaluation_failed"})

    def log_message(self, format: str, *args: Any) -> None:
        return


def main() -> None:
    parser = argparse.ArgumentParser(description="Live tennis set-end webhook")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    server = ThreadingHTTPServer((args.host, args.port), WebhookHandler)
    print(f"Live score webhook listening on http://{args.host}:{args.port}")
    server.serve_forever()


if __name__ == "__main__":
    main()
