"""
scraper_flashscore.py
---------------------
Scrape **completed** tennis match results from Flashscore.

Flashscore serves roughly the last 8 days of results through offset feeds
(`f_2_{offset}_2_en-gb_1`, offset 0 = today, -1 = yesterday, …); deeper
history is not available this way. Each day's raw feed payload is cached
so re-runs never re-fetch completed days (use --fresh-days to bypass the
cache for the newest days, whose matches may have finished after the first
capture). If plain requests are blocked, a Playwright browser fetches the
same feed URLs.

The feed is the same custom-delimiter format as the live feed documented
in 05_scheduling.md (fields delimited by ¬ and ÷, sections by ~); only
finished matches (status code "3") are kept. Tournament headers carry a
circuit category (e.g. "ATP - SINGLES", "EXHIBITION - MEN", "ITF MEN -
SINGLES") preserved in the `fs_category` column so downstream consumers
can keep exhibitions/WTA/doubles out of an ATP singles model.

Output: data_files/flashscore_results_<year>.csv  (Sackmann schema +
fs_category), partitioned by each match's own year.

Usage:
    python scraper_flashscore.py                       # last 8 days → yesterday
    python scraper_flashscore.py --fresh-days 3        # daily refresh
    python scraper_flashscore.py --start-date 2026-12-28 --end-date 2026-12-31
    python scraper_flashscore.py --clear-cache
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pandas as pd

# ---------------------------------------------------------------------------
# Paths / constants
# ---------------------------------------------------------------------------
BASE_DIR  = Path(__file__).parent
CACHE_DIR = BASE_DIR / "cache" / "flashscore"
OUT_DIR   = BASE_DIR / "data_files"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Live feed URL (from 05_scheduling.md) – works for today's matches
FS_LIVE_URL = "https://www.flashscore.com/x/feed/f_2_0_2_en-gb_1"

# Results-by-day feed: day offsets from today (0 = today, -1 = yesterday, …).
# Flashscore serves roughly the last 8 days this way; deeper offsets return an
# empty payload. (The old d_su_1_en-gb_1_{ts} dated feed no longer exists.)
FS_OFFSET_FEED = "https://www.flashscore.com/x/feed/f_2_{offset}_2_en-gb_1"
FS_MAX_LOOKBACK = 8

# Results archive page – Playwright navigates here per date
FS_RESULTS_BASE = "https://www.flashscore.com/tennis/#/results/"

FS_HEADERS = {
    "x-fsign":          "SW9D1eZo",
    "User-Agent":       "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                        "AppleWebKit/537.36 (KHTML, like Gecko) "
                        "Chrome/120.0.0.0 Safari/537.36",
    "Referer":          "https://www.flashscore.com/tennis/",
    "Accept":           "*/*",
    "Accept-Language":  "en-GB,en;q=0.9",
    "Origin":           "https://www.flashscore.com",
}

PAGE_DELAY_MS = 3_000   # wait after page load before closing

SACKMANN_COLS = [
    "tourney_id", "tourney_name", "surface", "draw_size", "tourney_level",
    "tourney_date", "match_num",
    "winner_id", "winner_seed", "winner_entry",
    "winner_name", "winner_hand", "winner_ht", "winner_ioc", "winner_age",
    "loser_id",  "loser_seed",  "loser_entry",
    "loser_name",  "loser_hand",  "loser_ht",  "loser_ioc",  "loser_age",
    "score", "best_of", "round", "minutes",
    "w_ace", "w_df", "w_svpt", "w_1stIn", "w_1stWon", "w_2ndWon",
    "w_SvGms", "w_bpSaved", "w_bpFaced",
    "l_ace", "l_df", "l_svpt", "l_1stIn", "l_1stWon", "l_2ndWon",
    "l_SvGms", "l_bpSaved", "l_bpFaced",
    "winner_rank", "winner_rank_points",
    "loser_rank",  "loser_rank_points",
]

LEVEL_MAP = {
    "grand slam":    "G",
    "masters 1000":  "M",
    "atp finals":    "F",
    "atp 500":       "A",
    "atp 250":       "A",
    "challenger":    "C",
    "itf":           "I",
    "davis cup":     "D",
}


# ---------------------------------------------------------------------------
# Cache helpers (raw feed text)
# ---------------------------------------------------------------------------

def _cache_path(key: str) -> Path:
    h = hashlib.md5(key.encode()).hexdigest()
    return CACHE_DIR / f"{h}.txt"


def load_cache(key: str) -> str | None:
    p = _cache_path(key)
    return p.read_text(encoding="utf-8", errors="replace") if p.exists() else None


def save_cache(key: str, text: str) -> None:
    _cache_path(key).write_text(text, encoding="utf-8")


# ---------------------------------------------------------------------------
# Feed parsing logic (same delimiter format as live feed)
# ---------------------------------------------------------------------------

def _parse_fields(section: str) -> dict[str, str]:
    fields: dict[str, str] = {}
    for part in section.split("\xac"):   # ¬  (0xAC)
        if "\xf7" in part:               # ÷  (0xF7)
            k, _, v = part.partition("\xf7")
            fields[k] = v
    return fields


def _extract_surface(header: str) -> str:
    h = header.lower()
    if "clay"   in h: return "Clay"
    if "grass"  in h: return "Grass"
    if "carpet" in h: return "Carpet"
    return "Hard"


def _extract_tournament_name(header: str) -> str:
    if ": " in header:
        header = header.split(": ", 1)[1]
    if ", " in header:
        header = header.rsplit(", ", 1)[0]
    return header.strip()


def _extract_level(header: str, category: str = "") -> str:
    if category.startswith("EXHIBITION"):
        return "E"   # exhibitions never count toward the model's match pool
    h = (category + " " + header).lower()
    for k, v in LEVEL_MAP.items():
        if k in h:
            return v
    return "A"


def _extract_category(header: str) -> str:
    """
    Circuit/draw prefix before ': ' in a tournament header, e.g.
    'ATP - SINGLES', 'ATP - DOUBLES', 'ITF MEN - SINGLES',
    'EXHIBITION - MEN', 'MIXED DOUBLES', 'TEAMS - MIX'.
    """
    if ": " in header:
        return header.split(": ", 1)[0].strip().upper()
    return ""


def _build_score(fields: dict) -> str:
    """Reconstruct set scores from BA/BB (set1 p1/p2), BC/BD, BE/BF."""
    sets = []
    for p1_key, p2_key in [("BA", "BB"), ("BC", "BD"), ("BE", "BF"), ("BG", "BH")]:
        s1 = fields.get(p1_key, "")
        s2 = fields.get(p2_key, "")
        if s1 and s2:
            sets.append(f"{s1}-{s2}")
    return " ".join(sets)


def _determine_winner(fields: dict) -> tuple[str, str]:
    """
    Return (winner_name, loser_name) based on the feed's own data.
    Flashscore AE = player1 name, AF = player2 name.

    AG/AH carry the sets won by each side as computed by Flashscore itself —
    authoritative even for mid-match retirements and best-of-five matches.
    Fall back to counting set scores (BA/BB, BC/BD, …) when absent.
    """
    p1 = fields.get("AE", "")
    p2 = fields.get("AF", "")
    try:
        s1 = int(fields.get("AG", "") or 0)
        s2 = int(fields.get("AH", "") or 0)
        if s1 or s2:
            return (p1, p2) if s1 > s2 else (p2, p1)
    except (ValueError, TypeError):
        pass
    p1_sets = p2_sets = 0
    for p1_key, p2_key in [("BA", "BB"), ("BC", "BD"), ("BE", "BF"), ("BG", "BH")]:
        try:
            s1 = int(fields.get(p1_key, 0) or 0)
            s2 = int(fields.get(p2_key, 0) or 0)
            if s1 > s2: p1_sets += 1
            elif s2 > s1: p2_sets += 1
        except (ValueError, TypeError):
            pass
    if p2_sets > p1_sets:
        return p2, p1
    return p1, p2   # default to p1 if equal / undetermined


def parse_feed(raw: str, target_date_str: str = "") -> list[dict]:
    """
    Parse a Flashscore custom-delimited feed into a list of match dicts.
    Only includes finished matches (status code AB == "3").
    """
    current_tourney   = ""
    current_surface   = "Hard"
    current_level     = "A"
    current_category  = ""
    current_date_norm = target_date_str.replace("-", "") if target_date_str else ""
    rows: list[dict] = []
    match_num = 0

    for section in raw.split("~"):
        if not section:
            continue
        fields = _parse_fields(section)

        # Tournament header section
        if "ZA" in fields:
            hdr = fields["ZA"]
            current_tourney   = _extract_tournament_name(hdr)
            current_surface   = _extract_surface(hdr)
            current_category  = _extract_category(hdr)
            current_level     = _extract_level(hdr, current_category)
            current_date_norm = ""   # reset per tournament
            continue

        if "AA" not in fields:
            continue

        # Only finished matches
        status = fields.get("AB", "0")
        if status != "3":
            continue

        p1_name = fields.get("AE", "")
        p2_name = fields.get("AF", "")
        if not p1_name or not p2_name:
            continue

        # Start time → YYYYMMDD
        ts_raw = fields.get("AD", "")
        if ts_raw:
            try:
                dt = datetime.fromtimestamp(int(ts_raw), tz=timezone.utc)
                date_norm = dt.strftime("%Y%m%d")
            except (ValueError, TypeError):
                date_norm = current_date_norm
        else:
            date_norm = current_date_norm

        score   = _build_score(fields)
        winner, loser = _determine_winner(fields)

        # Skip walkover/retirement proxies (empty scores)
        if not score:
            continue

        match_num += 1
        slug = re.sub(r"[^\w]", "", current_tourney or "UNKNOWN")
        tourney_id = f"{date_norm[:4]}-{slug[:10].upper()}" if date_norm else f"UNK-{slug[:10].upper()}"

        rows.append({
            "tourney_id":          tourney_id,
            "tourney_name":        current_tourney,
            "surface":             current_surface,
            "draw_size":           None,
            "tourney_level":       current_level,
            "tourney_date":        date_norm,
            "match_num":           match_num,
            "winner_id":           "",
            "winner_seed":         "",
            "winner_entry":        "",
            "winner_name":         winner,
            "winner_hand":         "",
            "winner_ht":           None,
            "winner_ioc":          "",
            "winner_age":          None,
            "loser_id":            "",
            "loser_seed":          "",
            "loser_entry":         "",
            "loser_name":          loser,
            "loser_hand":          "",
            "loser_ht":            None,
            "loser_ioc":           "",
            "loser_age":           None,
            "score":               score,
            "best_of":             3,
            "round":               fields.get("BZ", ""),
            "minutes":             None,
            "w_ace": None, "w_df": None, "w_svpt": None,
            "w_1stIn": None, "w_1stWon": None, "w_2ndWon": None,
            "w_SvGms": None, "w_bpSaved": None, "w_bpFaced": None,
            "l_ace": None, "l_df": None, "l_svpt": None,
            "l_1stIn": None, "l_1stWon": None, "l_2ndWon": None,
            "l_SvGms": None, "l_bpSaved": None, "l_bpFaced": None,
            "winner_rank": None, "winner_rank_points": None,
            "loser_rank":  None, "loser_rank_points":  None,
            "fs_category":        current_category,
        })

    return rows


# ---------------------------------------------------------------------------
# Fetch a single day's completed results via Playwright
# ---------------------------------------------------------------------------

async def fetch_day_playwright(target: date) -> str:
    """
    Fetch the Flashscore results feed for `target` date with a real browser
    (fallback when plain requests are blocked). Navigates the results page
    first so the feed request looks like it comes from a browsing session.
    """
    offset = int((target - date.today()).days)
    if offset < -FS_MAX_LOOKBACK:
        return ""
    feed_url = FS_OFFSET_FEED.format(offset=offset)

    try:
        from playwright.async_api import async_playwright, TimeoutError as PWTimeout
    except ImportError:
        print(" (playwright unavailable)", end="", flush=True)
        return ""

    captured_text = []

    try:
        async with async_playwright() as pw:
            browser = await pw.chromium.launch(headless=True)
            context = await browser.new_context(
                user_agent=FS_HEADERS["User-Agent"],
                extra_http_headers={
                    "x-fsign":         FS_HEADERS["x-fsign"],
                    "Referer":         FS_HEADERS["Referer"],
                    "Accept-Language": FS_HEADERS["Accept-Language"],
                },
                viewport={"width": 1280, "height": 900},
            )

            async def on_response(response):
                url = response.url
                # Capture any feed response (contains our custom delimiter chars)
                if "flashscore.com/x/feed" in url or "x/feed" in url:
                    try:
                        text = await response.text()
                        if "\xac" in text or "\xf7" in text:   # ¬ ÷
                            captured_text.append(text)
                    except Exception:
                        pass

            page = await context.new_page()
            page.on("response", on_response)

            # Navigate to the results page for this date
            results_url = FS_RESULTS_BASE
            try:
                await page.goto(results_url, wait_until="networkidle", timeout=30_000)
            except PWTimeout:
                pass

            # Also try direct feed URL
            try:
                resp = await page.goto(feed_url, wait_until="domcontentloaded", timeout=15_000)
                if resp and resp.ok:
                    text = await resp.text()
                    if "\xac" in text or "\xf7" in text:
                        captured_text.append(text)
            except PWTimeout:
                pass

            await page.wait_for_timeout(PAGE_DELAY_MS)
            await browser.close()
    except Exception as e:
        # Browser missing, blocked, or crashed — never abort the whole
        # scrape; the day is simply skipped (or served by the cache).
        print(f" (playwright failed: {str(e)[:80]})", end="", flush=True)
        return ""

    return "\n".join(captured_text)


async def fetch_day_requests(target: date) -> tuple[str, int]:
    """
    Try to fetch the Flashscore results feed for `target` date using requests.
    Returns (payload, http_status); status 0 means a transport error. A 200
    with no delimiter payload is a legitimately empty day (retention edge),
    not a block.
    """
    offset = int((target - date.today()).days)
    if offset < -FS_MAX_LOOKBACK:
        return "", 200   # beyond feed retention — empty, not blocked
    feed_url = FS_OFFSET_FEED.format(offset=offset)

    import requests as _requests
    try:
        resp = _requests.get(feed_url, headers=FS_HEADERS, timeout=15)
        if resp.ok and ("\xac" in resp.text or "\xf7" in resp.text):
            return resp.text, 200
        return "", resp.status_code
    except Exception:
        return "", 0


# ---------------------------------------------------------------------------
# Main scrape loop
# ---------------------------------------------------------------------------

async def scrape_date_range(start: date, end: date,
                             fresh_days: int = 0) -> pd.DataFrame:
    """
    Iterate over each day in [start, end] and collect completed matches.
    Uses requests first (fast); falls back to Playwright if blocked.

    Days within `fresh_days` of today skip the payload cache on read (their
    matches may have finished after the payload was first captured) but can
    still fall back to a cached copy if the fresh fetch returns nothing.
    """
    all_rows: list[dict] = []
    seen_keys: set[str] = set()
    today = date.today()

    current = start
    while current <= end:
        date_str = current.strftime("%Y-%m-%d")
        cache_key = f"fs_{date_str}"
        print(f"  [FS] {date_str}", end="", flush=True)

        is_fresh = (today - current).days <= max(fresh_days, 0)
        raw = None if is_fresh else load_cache(cache_key)
        if raw is None:
            raw, status = await fetch_day_requests(current)
            if not raw and status in (0, 401, 403, 429):
                # genuinely blocked (bot check / rate limit) — try a real browser
                print(f" → requests blocked (HTTP {status or 'err'}), "
                      "trying Playwright…", end="", flush=True)
                raw = await fetch_day_playwright(current)
            elif not raw:
                print(f" — feed empty (HTTP {status})", end="", flush=True)
            if raw:
                save_cache(cache_key, raw)
            elif is_fresh and (cached := load_cache(cache_key)):
                raw = cached
                print(" — fresh fetch empty, using cached payload", end="", flush=True)
        if not raw:
            print(" — no data")
            current += timedelta(days=1)
            continue

        rows = parse_feed(raw, date_str)

        added = 0
        for r in rows:
            dup_key = (
                f"{r['tourney_date']}|"
                f"{min(r['winner_name'], r['loser_name'])}|"
                f"{max(r['winner_name'], r['loser_name'])}"
            )
            if dup_key in seen_keys:
                continue
            seen_keys.add(dup_key)
            all_rows.append(r)
            added += 1

        print(f" — {added} new matches")
        current += timedelta(days=1)
        await asyncio.sleep(0.3)

    df = pd.DataFrame(all_rows, columns=SACKMANN_COLS + ["fs_category"])
    df = df.sort_values("tourney_date").reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Scrape Flashscore completed results")
    parser.add_argument("--year",       type=int, default=None,
                        help="Legacy: only used with no --start-date to pick a year")
    parser.add_argument("--start-date", type=str, default=None,
                        help="YYYY-MM-DD  (default: 8 days ago — the feed's retention)")
    parser.add_argument("--end-date",   type=str, default=None,
                        help="YYYY-MM-DD  (defaults to yesterday)")
    parser.add_argument("--fresh-days", type=int, default=0,
                        help="Re-fetch the newest N days instead of trusting the "
                             "payload cache (matches may have finished after "
                             "the first capture)")
    parser.add_argument("--clear-cache", action="store_true")
    args = parser.parse_args()

    if args.clear_cache:
        for f in CACHE_DIR.glob("*.txt"):
            f.unlink()
        print(f"[FS] Cache cleared ({CACHE_DIR})")

    today = date.today()
    yesterday = today - timedelta(days=1)
    start = date.fromisoformat(args.start_date) if args.start_date \
        else today - timedelta(days=FS_MAX_LOOKBACK)
    if args.end_date:
        end = date.fromisoformat(args.end_date)
    elif args.year:
        end = min(date(args.year, 12, 31), yesterday)
    else:
        end = yesterday

    print(f"[FS] Scraping {start} → {end}…")
    df = asyncio.run(scrape_date_range(start, end, fresh_days=args.fresh_days))

    if df.empty:
        print("[FS] No data scraped.")
        return

    # Drop rows without a usable date — they cannot be keyed or supplemented
    df["tourney_date"] = df["tourney_date"].astype(str)
    undated = df["tourney_date"].isin(["", "None", "nan"])
    if undated.any():
        print(f"[FS] Dropping {int(undated.sum())} rows without a match date")
        df = df[~undated]

    # Partition by the match's own year so a New-Year-spanning window lands
    # in the right per-year file.
    for yr, grp in df.groupby(df["tourney_date"].str[:4]):
        out = grp.sort_values("tourney_date").reset_index(drop=True)
        out_path = OUT_DIR / f"flashscore_results_{yr}.csv"
        out.to_csv(out_path, index=False)
        print(f"[FS] Saved {len(out)} matches → {out_path}")


if __name__ == "__main__":
    main()
