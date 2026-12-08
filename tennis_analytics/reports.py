"""Weekly previews, value newsletters, alerts, and live score webhooks."""

from __future__ import annotations

from dataclasses import dataclass
from email.message import EmailMessage
from typing import Any, Callable
import json
import smtplib

import pandas as pd

from .market import find_value_bets


def weekly_preview_markdown(
    tournaments: pd.DataFrame,
    selections: pd.DataFrame,
    generated_at: str | None = None,
) -> str:
    generated = generated_at or pd.Timestamp.now(tz="UTC").isoformat()
    lines = ["# Weekly Tennis Preview", "", f"Generated: {generated}", ""]
    if tournaments.empty:
        lines.extend(["## Tournaments", "", "No tournament schedule is currently available.", ""])
    else:
        lines.extend(["## Tournaments", ""])
        for _, row in tournaments.iterrows():
            surface = row.get("surface", "Unknown")
            tour = row.get("tour", "ATP/WTA")
            lines.append(f"- **{row.get('tournament', row.get('tourney_name', 'Tournament'))}** · {tour} · {surface}")
        lines.append("")
    lines.extend(["## Paper value selections", ""])
    if selections.empty:
        lines.append("No selections clear the configured edge and reliability thresholds.")
    else:
        for _, row in selections.head(10).iterrows():
            player = row.get("selection", row.get("player", "Selection"))
            opponent = row.get("opponent", "opponent")
            lines.append(
                f"- **{player} vs {opponent}** — model {float(row['model_probability']):.1%}, "
                f"market {float(row['market_probability']):.1%}, edge {float(row['edge']):+.1%}"
            )
    lines.extend(["", "> Research preview only. Flat stakes; abstain on stale odds or identity conflicts."])
    return "\n".join(lines)


def value_newsletter(
    candidates: pd.DataFrame,
    min_edge: float = 0.03,
    top_n: int = 5,
) -> str:
    picks = find_value_bets(candidates, min_edge=min_edge).head(top_n)
    return weekly_preview_markdown(pd.DataFrame(), picks)


def favorable_draw_alerts(
    value_players: pd.DataFrame,
    draw_probabilities: pd.DataFrame,
    min_title_probability: float = 0.03,
    min_edge: float = 0.03,
) -> pd.DataFrame:
    values = value_players[value_players["edge"] >= min_edge]
    merged = values.merge(draw_probabilities, on="player", how="inner")
    alerts = merged[merged["champion"] >= min_title_probability].copy()
    alerts["alert"] = alerts.apply(
        lambda row: f"{row['player']} combines {row['edge']:.1%} match value with a {row['champion']:.1%} title path",
        axis=1,
    )
    return alerts.sort_values(["edge", "champion"], ascending=False)


def draw_alert_message(alerts: pd.DataFrame) -> str:
    """Format favorable-path alerts for email or notification delivery."""
    if alerts.empty:
        return "No value selections currently have a favorable projected draw path."
    lines = ["# Favorable Draw Alerts", ""]
    lines.extend(f"- {text}" for text in alerts["alert"].astype(str))
    return "\n".join(lines)


def send_email(
    subject: str,
    body: str,
    recipients: list[str],
    *,
    smtp_host: str,
    smtp_port: int = 587,
    username: str | None = None,
    password: str | None = None,
    sender: str | None = None,
    dry_run: bool = True,
) -> EmailMessage:
    """Build an email and send only when dry_run is explicitly disabled."""
    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = sender or username or "tennis-predictions@localhost"
    message["To"] = ", ".join(recipients)
    message.set_content(body)
    if dry_run:
        return message
    with smtplib.SMTP(smtp_host, smtp_port, timeout=30) as client:
        client.starttls()
        if username and password:
            client.login(username, password)
        client.send_message(message)
    return message


@dataclass
class LiveScoreWebhook:
    """Idempotent set-end event handler that triggers model re-evaluation."""

    reevaluate: Callable[[dict[str, Any]], dict[str, Any]]
    seen_events: set[str]

    def __init__(self, reevaluate: Callable[[dict[str, Any]], dict[str, Any]]):
        self.reevaluate = reevaluate
        self.seen_events = set()

    def handle(self, payload: dict[str, Any] | str) -> dict[str, Any]:
        data = json.loads(payload) if isinstance(payload, str) else dict(payload)
        event_id = str(data.get("event_id") or data.get("id") or "")
        if not event_id:
            raise ValueError("webhook payload requires event_id")
        if event_id in self.seen_events:
            return {"status": "duplicate", "event_id": event_id}
        self.seen_events.add(event_id)
        event = str(data.get("event", data.get("type", ""))).lower()
        if event not in {"set_end", "set_completed", "period_end"}:
            return {"status": "ignored", "event_id": event_id}
        prediction = self.reevaluate(data)
        return {"status": "reevaluated", "event_id": event_id, "prediction": prediction}
