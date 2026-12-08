"""Free Live Tennis API client and ESPN fallback for WTA fixtures."""

from __future__ import annotations

import os
from datetime import date, timedelta
from pathlib import Path

import requests

_BASE = "https://api.livetennisapi.com/api/public/v1"
_TIMEOUT = 12


def _load_key() -> str:
    key = os.environ.get("LIVE_TENNIS_API_KEY", "").strip()
    if key:
        return key

    env_path = Path(__file__).with_name(".env")
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8-sig").splitlines():
            line = line.strip()
            if line.startswith("LIVE_TENNIS_API_KEY="):
                return line.split("=", 1)[1].strip().strip('"').strip("'")

    return ""


def _get_live_matches(start: date, end: date) -> list[dict]:
    key = _load_key()
    if not key:
        raise RuntimeError("LIVE_TENNIS_API_KEY is not configured.")

    rows: list[dict] = []
    offset = 0
    limit = 200
    while True:
        response = requests.get(
            f"{_BASE}/matches",
            headers={"X-API-Key": key},
            params={
                "status": "upcoming",
                "tour": "wta",
                "draw": "singles",
                "from": start.isoformat(),
                "to": end.isoformat(),
                "limit": limit,
                "offset": offset,
            },
            timeout=_TIMEOUT,
        )
        if response.status_code == 401:
            raise RuntimeError("Live Tennis API rejected LIVE_TENNIS_API_KEY.")
        if response.status_code == 403:
            raise RuntimeError("Live Tennis API denied access to upcoming fixtures.")
        if response.status_code == 429:
            raise RuntimeError("Live Tennis API daily or per-minute request limit reached.")
        response.raise_for_status()
        payload = response.json()
        page = payload.get("data", [])
        rows.extend(page)
        meta = payload.get("meta", {})
        offset += len(page)
        if not page or not meta.get("has_more"):
            break
    return rows


def _normalize_live_row(match: dict) -> dict | None:
    players = match.get("players") or {}
    p1 = players.get("p1") or {}
    p2 = players.get("p2") or {}
    name1 = p1.get("name") if isinstance(p1, dict) else str(p1 or "")
    name2 = p2.get("name") if isinstance(p2, dict) else str(p2 or "")
    if not name1 or not name2 or "/" in name1 or "/" in name2:
        return None

    scheduled = match.get("scheduled_time")
    return {
        "match_id": match.get("id"),
        "fixture_id": match.get("id"),
        "date": scheduled,
        "player1_name": name1,
        "player2_name": name2,
        "player1_ranking": p1.get("ranking") if isinstance(p1, dict) else None,
        "player2_ranking": p2.get("ranking") if isinstance(p2, dict) else None,
        "tournament": match.get("tournament") or "WTA",
        "surface": match.get("surface"),
        "round": match.get("round") or "",
        "status": match.get("status") or "scheduled",
        "odds_p1": None,
        "odds_p2": None,
        "source": "Live Tennis API",
    }


def _get_espn_matches(start: date, end: date) -> list[dict]:
    response = requests.get(
        "https://site.api.espn.com/apis/site/v2/sports/tennis/wta/scoreboard",
        params={"dates": f"{start:%Y%m%d}-{end:%Y%m%d}"},
        timeout=_TIMEOUT,
    )
    response.raise_for_status()
    payload = response.json()
    rows = []
    for event in payload.get("events", []):
        competition = (event.get("competitions") or [{}])[0]
        competitors = competition.get("competitors") or []
        if len(competitors) < 2:
            continue
        names = [
            (c.get("athlete") or {}).get("displayName")
            or c.get("displayName")
            or (c.get("team") or {}).get("displayName")
            for c in competitors[:2]
        ]
        if not all(names) or any("/" in name for name in names):
            continue
        tournament = (event.get("season") or {}).get("name") or event.get("name") or "WTA"
        venue = competition.get("venue") or {}
        status = ((competition.get("status") or {}).get("type") or {}).get("name", "scheduled")
        rows.append({
            "match_id": event.get("id"),
            "fixture_id": event.get("id"),
            "date": event.get("date"),
            "player1_name": names[0],
            "player2_name": names[1],
            "tournament": tournament,
            "surface": None,
            "round": event.get("round", {}).get("displayName", ""),
            "status": status,
            "odds_p1": None,
            "odds_p2": None,
            "venue": venue.get("fullName"),
            "source": "ESPN",
        })
    return rows


def get_wta_matches(days_ahead: int = 0) -> tuple[list[dict], str]:
    """Fetch WTA singles fixtures; fall back to ESPN if the free API fails or is empty."""
    start = date.today()
    end = start + timedelta(days=max(0, int(days_ahead)))
    try:
        rows = [
            normalized
            for match in _get_live_matches(start, end)
            if (normalized := _normalize_live_row(match)) is not None
        ]
        if rows:
            return rows, "Live Tennis API"
        primary_error = "Live Tennis API returned no WTA fixtures for this date range."
    except Exception as exc:
        primary_error = str(exc)

    try:
        rows = _get_espn_matches(start, end)
        return rows, "ESPN" if rows else f"ESPN (no fixtures); {primary_error}"
    except Exception as exc:
        raise RuntimeError(f"Live Tennis API: {primary_error} ESPN: {exc}") from exc
