"""Canonical identity and timestamped observation contract.

Every schedule, status, price, and model snapshot carries ``observed_at``.
Forecasts use a canonical player-A target and can be exported in both
orientations, preventing the winner-oriented audit ambiguity described in the
2026 model review.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable
import re
import unicodedata

import pandas as pd


VALID_STATUSES = {
    "scheduled",
    "live",
    "completed",
    "retired",
    "walkover",
    "cancelled",
    "postponed",
    "abandoned",
    "unknown",
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def ensure_observed_at(value: str | datetime | None = None) -> str:
    if value is None:
        return utc_now()
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts.isoformat().replace("+00:00", "Z")


def normalize_alias(name: str) -> str:
    text = unicodedata.normalize("NFKD", str(name)).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def normalize_match_status(status: str | None, score: str | None = None) -> str:
    text = f"{status or ''} {score or ''}".upper()
    if "W/O" in text or "WALKOVER" in text:
        return "walkover"
    if "RET" in text or "RETIRED" in text or "MEDICAL" in text:
        return "retired"
    if "ABN" in text or "ABANDON" in text:
        return "abandoned"
    if "POSTP" in text:
        return "postponed"
    if "CANCEL" in text:
        return "cancelled"
    clean = str(status or "unknown").strip().lower()
    return clean if clean in VALID_STATUSES else "unknown"


@dataclass(frozen=True)
class ForecastSnapshot:
    match_id: str
    player_a_id: str
    player_b_id: str
    probability_a: float
    prediction_time: str
    model_version: str
    conditional_on_completion_a: float | None = None
    unconditional_a: float | None = None
    market_probability_a: float | None = None
    surface: str | None = None
    tour: str | None = None
    tournament_level: str | None = None
    round: str | None = None
    identity_status: str = "resolved"
    source_coverage: float = 1.0

    def __post_init__(self) -> None:
        for field in (
            "probability_a",
            "conditional_on_completion_a",
            "unconditional_a",
            "market_probability_a",
            "source_coverage",
        ):
            value = getattr(self, field)
            if value is not None and not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{field} must be between 0 and 1")
        if self.player_a_id == self.player_b_id:
            raise ValueError("player_a_id and player_b_id must differ")

    def both_orientations(self) -> list[dict[str, Any]]:
        base = asdict(self)
        rows = []
        for target, opponent, probability, orientation in (
            (self.player_a_id, self.player_b_id, self.probability_a, "A"),
            (self.player_b_id, self.player_a_id, 1.0 - self.probability_a, "B"),
        ):
            row = dict(base)
            row.update(
                target_player_id=target,
                opponent_player_id=opponent,
                target_probability=float(probability),
                target_orientation=orientation,
                observed_at=ensure_observed_at(self.prediction_time),
            )
            rows.append(row)
        return rows


class PlayerIdentityResolver:
    """Reviewable aliases across TML, tours, ITF, score, and book sources."""

    def __init__(self, aliases: pd.DataFrame | None = None):
        self._rows: list[dict[str, Any]] = []
        if aliases is not None and not aliases.empty:
            for row in aliases.to_dict("records"):
                self.add_alias(**row)

    def add_alias(
        self,
        canonical_player_id: str,
        alias: str,
        source: str = "manual",
        source_player_id: str | None = None,
        status: str = "approved",
        reviewed_at: str | None = None,
        **_: Any,
    ) -> None:
        if status not in {"approved", "pending", "rejected"}:
            raise ValueError("status must be approved, pending, or rejected")
        self._rows.append(
            {
                "canonical_player_id": str(canonical_player_id),
                "alias": str(alias),
                "alias_key": normalize_alias(alias),
                "source": str(source).lower(),
                "source_player_id": None if source_player_id is None else str(source_player_id),
                "status": status,
                "reviewed_at": ensure_observed_at(reviewed_at) if reviewed_at else None,
            }
        )

    def resolve(
        self,
        alias: str,
        source: str | None = None,
        source_player_id: str | None = None,
    ) -> tuple[str | None, str]:
        candidates = [row for row in self._rows if row["status"] == "approved"]
        if source_player_id is not None:
            exact = [
                row for row in candidates
                if row["source_player_id"] == str(source_player_id)
                and (source is None or row["source"] == source.lower())
            ]
            ids = {row["canonical_player_id"] for row in exact}
            if len(ids) == 1:
                return ids.pop(), "resolved"
            if len(ids) > 1:
                return None, "conflict"
        key = normalize_alias(alias)
        matches = [
            row for row in candidates
            if row["alias_key"] == key and (source is None or row["source"] in {source.lower(), "manual"})
        ]
        ids = {row["canonical_player_id"] for row in matches}
        if len(ids) == 1:
            return ids.pop(), "resolved"
        if len(ids) > 1:
            return None, "conflict"
        return None, "unresolved"

    def aliases_frame(self) -> pd.DataFrame:
        columns = [
            "canonical_player_id", "alias", "alias_key", "source",
            "source_player_id", "status", "reviewed_at",
        ]
        return pd.DataFrame(self._rows, columns=columns)

    def conflicts(self) -> pd.DataFrame:
        frame = self.aliases_frame()
        if frame.empty:
            return frame
        counts = frame[frame["status"] == "approved"].groupby("alias_key")["canonical_player_id"].nunique()
        keys = counts[counts > 1].index
        return frame[frame["alias_key"].isin(keys)].sort_values(["alias_key", "source"])


class ObservationStore:
    """Append-only in-memory store with optional CSV persistence by kind."""

    KINDS = ("schedule", "status", "price", "forecast")

    def __init__(self, directory: str | Path | None = None):
        self.directory = Path(directory) if directory is not None else None
        self._rows: dict[str, list[dict[str, Any]]] = {kind: [] for kind in self.KINDS}
        if self.directory is not None:
            self.directory.mkdir(parents=True, exist_ok=True)
            for kind in self.KINDS:
                path = self.directory / f"{kind}_observations.csv"
                if path.exists():
                    self._rows[kind] = pd.read_csv(path).to_dict("records")

    def _append(self, kind: str, row: dict[str, Any]) -> dict[str, Any]:
        if kind not in self._rows:
            raise ValueError(f"unknown observation kind: {kind}")
        payload = dict(row)
        payload["observed_at"] = ensure_observed_at(payload.get("observed_at"))
        self._rows[kind].append(payload)
        if self.directory is not None:
            pd.DataFrame(self._rows[kind]).to_csv(
                self.directory / f"{kind}_observations.csv", index=False
            )
        return payload

    def append_schedule(self, **row: Any) -> dict[str, Any]:
        required = {"match_id", "player_a_id", "player_b_id", "scheduled_at", "source"}
        missing = required - row.keys()
        if missing:
            raise ValueError(f"schedule missing: {sorted(missing)}")
        return self._append("schedule", row)

    def append_status(self, **row: Any) -> dict[str, Any]:
        if "match_id" not in row:
            raise ValueError("status observation requires match_id")
        row["status"] = normalize_match_status(row.get("status"), row.get("score"))
        return self._append("status", row)

    def append_price(self, **row: Any) -> dict[str, Any]:
        required = {"match_id", "bookmaker", "market", "player_a_odds", "player_b_odds", "source"}
        missing = required - row.keys()
        if missing:
            raise ValueError(f"price missing: {sorted(missing)}")
        for key in ("player_a_odds", "player_b_odds"):
            if float(row[key]) <= 1.0:
                raise ValueError(f"{key} must be decimal odds greater than 1")
        return self._append("price", row)

    def append_forecast(self, forecast: ForecastSnapshot) -> list[dict[str, Any]]:
        return [self._append("forecast", row) for row in forecast.both_orientations()]

    def frame(self, kind: str) -> pd.DataFrame:
        if kind not in self._rows:
            raise ValueError(f"unknown observation kind: {kind}")
        return pd.DataFrame(self._rows[kind])

    def aligned_forecasts_and_prices(self, max_age_minutes: int = 60) -> pd.DataFrame:
        forecasts = self.frame("forecast")
        prices = self.frame("price")
        if forecasts.empty or prices.empty:
            return pd.DataFrame()
        f = forecasts[forecasts["target_orientation"] == "A"].copy()
        p = prices.copy()
        f["observed_at"] = pd.to_datetime(f["observed_at"], utc=True)
        p["observed_at"] = pd.to_datetime(p["observed_at"], utc=True)
        rows: list[dict[str, Any]] = []
        for _, forecast in f.iterrows():
            candidates = p[
                (p["match_id"] == forecast["match_id"])
                & (p["observed_at"] <= forecast["observed_at"])
            ].sort_values("observed_at")
            if candidates.empty:
                continue
            price = candidates.iloc[-1]
            age = (forecast["observed_at"] - price["observed_at"]).total_seconds() / 60
            row = {**forecast.to_dict(), **{f"price_{k}": v for k, v in price.to_dict().items()}}
            row["price_age_minutes"] = age
            row["reliable"] = bool(
                age <= max_age_minutes
                and forecast.get("identity_status", "resolved") == "resolved"
            )
            rows.append(row)
        return pd.DataFrame(rows)


def abstention_reason(
    identity_status: str = "resolved",
    odds_observed_at: str | datetime | None = None,
    now: str | datetime | None = None,
    max_age_minutes: int = 30,
    source_coverage: float = 1.0,
) -> str | None:
    if identity_status != "resolved":
        return f"identity_{identity_status}"
    if source_coverage < 0.5:
        return "insufficient_source_coverage"
    if odds_observed_at is None:
        return "missing_odds"
    observed = pd.Timestamp(odds_observed_at)
    current = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    observed = observed.tz_localize("UTC") if observed.tzinfo is None else observed.tz_convert("UTC")
    current = current.tz_localize("UTC") if current.tzinfo is None else current.tz_convert("UTC")
    if (current - observed).total_seconds() > max_age_minutes * 60:
        return "stale_odds"
    return None


def build_resolver_from_matches(frames: Iterable[pd.DataFrame], source: str = "tml") -> PlayerIdentityResolver:
    resolver = PlayerIdentityResolver()
    for frame in frames:
        for side in ("winner", "loser"):
            name_col, id_col = f"{side}_name", f"{side}_id"
            if name_col not in frame or id_col not in frame:
                continue
            for player_id, name in frame[[id_col, name_col]].dropna().drop_duplicates().itertuples(index=False):
                resolver.add_alias(str(player_id), str(name), source=source, source_player_id=str(player_id))
    return resolver
