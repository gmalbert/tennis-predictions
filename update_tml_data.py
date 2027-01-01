"""
update_tml_data.py
------------------
Keeps the TennisMyLife (TML) dataset current by re-downloading only the
files that change frequently: the current year, current year challengers,
and the live ongoing-tourneys file.

Run this daily (or before each model refresh) to stay up to date.

Initial full download (one-time):
    PowerShell:
        New-Item -ItemType Directory -Force -Path .\tml-data | Out-Null
        Invoke-RestMethod 'https://stats.tennismylife.org/api/data-files' |
          Select-Object -ExpandProperty files |
          ForEach-Object { Invoke-WebRequest -Uri $_.url -OutFile (Join-Path '.\tml-data' $_.name) }

    Or download the ZIP directly:
        https://stats.tennismylife.org/api/download-all

Daily update:
    python update_tml_data.py
    python update_tml_data.py --year 2026          # explicit year
    python update_tml_data.py --full               # re-download ALL files
"""

import argparse
import datetime
import glob
import re
from pathlib import Path

import pandas as pd
import requests

TML_BASE = "https://stats.tennismylife.org/data"
TML_DATA = Path(__file__).parent / "tml-data"
TML_DATA.mkdir(exist_ok=True)

HEADERS = {"User-Agent": "tennis-predictions-updater/1.0"}


def _download(filename: str) -> bool:
    url  = f"{TML_BASE}/{filename}"
    dest = TML_DATA / filename
    try:
        r = requests.get(url, headers=HEADERS, timeout=30)
        r.raise_for_status()
        dest.write_bytes(r.content)
        print(f"  OK {filename} ({len(r.content)//1024} KB)")
        return True
    except requests.RequestException as e:
        print(f"  FAIL {filename}: {e}")
        return False


NEW_YEAR_GRACE_DAYS = 45  # TML lags ~2-3 weeks; refresh the previous year
                          # through mid-February so late-arriving results
                          # (and a late-publishing new year) are never missed.


def _needs_prev_year(year: int) -> bool:
    """
    True when the previous calendar year's TML files should also be
    refreshed alongside `year`:

    - During the first weeks of a new year, while December results are
      still trickling into the previous year's file (TML's ingest lag)
      and the new year's file may not even be published yet (TML 404s
      e.g. 2027.csv for the first days of January).
    - Any time the current year's main file is absent locally, which
      means upstream hasn't published it yet.
    """
    today = datetime.date.today()
    if today.year != year:
        return False
    early_year = today.timetuple().tm_yday <= NEW_YEAR_GRACE_DAYS
    current_missing = not (TML_DATA / f"{year}.csv").exists()
    return early_year or current_missing


def update(year: int | None = None, full: bool = False) -> None:
    if year is None:
        year = datetime.date.today().year

    if full:
        manifest = requests.get(
            "https://stats.tennismylife.org/api/data-files",
            headers=HEADERS, timeout=15
        ).json()["files"]
        files = [f["name"] for f in manifest]
        print(f"[TML] Full re-download: {len(files)} files")
    else:
        files = [
            f"{year}.csv",
            f"{year}_challenger.csv",
            "ongoing_tourneys.csv",
        ]
        print(f"[TML] Incremental update for {year}")
        if _needs_prev_year(year):
            files += [f"{year - 1}.csv", f"{year - 1}_challenger.csv"]
            print(f"[TML] New-year grace: also refreshing {year - 1} files")

    ok = sum(_download(f) for f in files)
    print(f"[TML] Done — {ok}/{len(files)} files updated.")


def _build_name_lookups() -> tuple[dict[str, str], dict[str, str]]:
    """
    Build (full-name → TML player-ID, last-name → TML player-ID) lookups
    from all TML annual main-tour files.

    TML IDs are proprietary (e.g. "B0BI"); they are NOT the same as Sackmann
    numeric IDs.  We derive them from TML's own name columns.
    """
    name_to_id: dict[str, str] = {}
    lastname_to_id: dict[str, str] = {}   # last word of name → id (for abbreviated names)
    for f in sorted(glob.glob(str(TML_DATA / "[0-9][0-9][0-9][0-9].csv"))):
        try:
            chunk = pd.read_csv(
                f,
                usecols=["winner_name", "winner_id", "loser_name", "loser_id"],
                low_memory=False,
            )
            for nc, ic in [("winner_name", "winner_id"), ("loser_name", "loser_id")]:
                for name, pid in zip(chunk[nc], chunk[ic]):
                    name = str(name or "").strip()
                    pid  = str(pid  or "").strip()
                    if not name or not pid or pid in ("nan", "None", ""):
                        continue
                    name_lower = name.lower()
                    name_to_id[name_lower] = pid
                    # Index by last token (surname) for abbreviated-name matching
                    last = name_lower.rsplit(" ", 1)[-1]
                    lastname_to_id.setdefault(last, pid)   # first occurrence wins
        except Exception:
            pass
    print(f"[supplement] Name->ID lookup: {len(name_to_id):,} full names, "
          f"{len(lastname_to_id):,} last-name entries")
    return name_to_id, lastname_to_id


def _make_id_resolver(name_to_id: dict[str, str],
                      lastname_to_id: dict[str, str]):
    """
    Return a resolver turning source-format player names ("Lastname F." or
    "Firstname Lastname") into TML player IDs ("" when unknown).
    """
    def _resolve_id(raw_name: str) -> str:
        name = str(raw_name or "").strip()
        # Direct full-name hit (handles unusual rows that already have full names)
        hit = name_to_id.get(name.lower())
        if hit:
            return hit
        # Extract surname from "Lastname F." → "Lastname"
        m_abbr = re.match(r"^(.+?)\s+[A-Z]\.$", name)
        if m_abbr:
            surname = m_abbr.group(1).lower().strip()
        else:
            # Fallback: last space-separated token
            surname = name.lower().rsplit(" ", 1)[-1]
        # Scan full-name dict for any entry whose last token matches
        for full, pid in name_to_id.items():
            if full.rsplit(" ", 1)[-1] == surname:
                return pid
        # Last resort: direct last-name index
        return lastname_to_id.get(surname, "")

    return _resolve_id


def _resolve_and_append(tml_path: Path, tml_df: pd.DataFrame,
                        new_rows: pd.DataFrame, resolve, source: str) -> None:
    """
    Resolve TML player IDs for `new_rows`, drop unresolvable ones, and
    append the rest to the TML annual file at `tml_path` (sorted by date).
    """
    new_rows = new_rows.copy()
    new_rows["winner_id"] = new_rows["winner_name"].apply(resolve)
    new_rows["loser_id"]  = new_rows["loser_name"].apply(resolve)

    resolved = new_rows[
        (new_rows["winner_id"].str.strip() != "") &
        (new_rows["loser_id"].str.strip()  != "")
    ].copy()
    n_dropped = len(new_rows) - len(resolved)
    if n_dropped:
        print(f"[{source}] Could not resolve IDs for {n_dropped} rows (unknown players)")

    # Drop matches already present (same date + same resolved player-ID
    # pair). TML's rows at its max date can be partial — e.g. when the year
    # file was seeded by a supplement — and the same match may arrive from
    # several sources. Names differ between sources; IDs do not.
    def _key(d, w, l):
        a, b = sorted((str(w).strip(), str(l).strip()))
        return (int(d), a, b)

    if ({"tourney_date", "winner_id", "loser_id"}.issubset(tml_df.columns)
            and not tml_df.empty):
        existing = {
            _key(d, w, l)
            for d, w, l in zip(tml_df["tourney_date"], tml_df["winner_id"], tml_df["loser_id"])
            if pd.notna(d) and str(w).strip() and str(l).strip()
        }
    else:
        existing = set()

    if existing:
        keys = [
            _key(d, w, l)
            for d, w, l in zip(resolved["tourney_date"], resolved["winner_id"], resolved["loser_id"])
        ]
        keep = [k not in existing for k in keys]
        n_dupes = len(resolved) - sum(keep)
        if n_dupes:
            print(f"[{source}] {n_dupes} rows already present — skipping duplicates")
        resolved = resolved[keep].copy()

    if resolved.empty:
        print(f"[{source}] No rows with resolved IDs — skipping")
        return

    # Never leak scraper-only helper columns into the TML schema
    resolved = resolved.drop(columns=["fs_category"], errors="ignore")

    d_min = int(resolved["tourney_date"].min())
    d_max = int(resolved["tourney_date"].max())
    print(f"[{source}] Appending {len(resolved)} rows "
          f"(dates {d_min} – {d_max}) to {tml_path.name}")

    combined = pd.concat([tml_df, resolved], ignore_index=True, sort=False)
    combined["tourney_date"] = pd.to_numeric(combined["tourney_date"], errors="coerce")
    combined = combined.sort_values(
        ["tourney_date", "tourney_id", "match_num"], na_position="last"
    ).reset_index(drop=True)
    combined.to_csv(tml_path, index=False)
    print(f"[{source}] {tml_path.name} saved — {len(combined):,} rows total")


def supplement_from_tennis_data_co_uk(year: int) -> None:
    """
    Download the tennis-data.co.uk XLSX for `year`, convert it to TML schema,
    and append any rows newer than TML's latest date for that year.

    This fills the typical 2–3 week lag in TML source data so that
    features.py (and therefore ELO ratings) stay current.

    Player IDs are resolved by matching the abbreviated TD name (e.g. "Djokovic N.")
    to TML-format IDs via a last-name lookup built from all existing TML CSVs.
    """
    try:
        import importlib
        td = importlib.import_module("ingest_tennis_data_co_uk")
    except ImportError as exc:
        print(f"[supplement] Could not import ingest_tennis_data_co_uk: {exc}")
        return

    tml_path = TML_DATA / f"{year}.csv"
    if not tml_path.exists():
        print(f"[supplement] {tml_path.name} not found — skipping")
        return

    # ── 1. Build name → TML player-ID lookups ──────────────────────────────────
    name_to_id, lastname_to_id = _build_name_lookups()
    _resolve_id = _make_id_resolver(name_to_id, lastname_to_id)

    # ── 2. Load TML max date ───────────────────────────────────────────────────
    tml_df = pd.read_csv(tml_path, low_memory=False)
    tml_df["tourney_date"] = pd.to_numeric(tml_df["tourney_date"], errors="coerce")
    tml_max = int(tml_df["tourney_date"].max())
    print(f"[supplement] TML max date for {year}: {tml_max}")

    # ── 3. Download & convert tennis-data.co.uk ───────────────────────────────
    # force=True: a committed copy of {year}.xlsx may exist in the repo and be
    # months stale; the supplement only makes sense with the current workbook.
    xlsx_path = td.download_xlsx(year, force=True)
    if xlsx_path is None:
        print(f"[supplement] tennis-data.co.uk {year}.xlsx unavailable — skipping")
        return

    td_df = td.convert_xlsx(xlsx_path, year)
    if td_df.empty:
        print("[supplement] Converted 0 rows — skipping")
        return

    td_df["tourney_date"] = pd.to_numeric(td_df["tourney_date"], errors="coerce")
    new_rows = td_df[td_df["tourney_date"] > tml_max].copy()
    if new_rows.empty:
        td_max = int(td_df["tourney_date"].max())
        print(f"[supplement] No new rows (TD max {td_max} <= TML max {tml_max})")
        if td_max < tml_max:
            # The lag-filling supplement can't do its job. Surface it as a
            # GitHub Actions warning annotation instead of a log line nobody
            # reads — this is exactly how a stale workbook went unnoticed
            # for months in 2026.
            print(
                "::warning::tennis-data.co.uk supplement is stale: workbook "
                f"data ends {td_max} while TML is at {tml_max}. The lag-filling "
                "supplement is inactive — ELO/features only see TML's lagged data."
            )
        return

    # ── 4. Resolve IDs and append ─────────────────────────────────────────────
    _resolve_and_append(tml_path, tml_df, new_rows, _resolve_id,
                        source="supplement")


def supplement_from_flashscore(year: int) -> None:
    """
    Append recent Flashscore results (ATP singles only) to TML's annual
    files, filling the gap newer than TML's max ingest date.

    tennis-data.co.uk stopped publishing in Nov 2026; Flashscore's offset
    feeds (see scraper_flashscore.py) cover roughly the last 8 days, which
    is fresher than TML's ~2–3 week ingest lag. Exhibitions, WTA, ITF and
    every doubles/teams draw are excluded — the model is built on TML's
    ATP singles files. Challenger rows go to the challenger file.
    Supplemented rows are transient: the next TML re-download replaces
    the file and the supplement re-appends whatever is still missing.
    """
    fs_csv = Path(__file__).parent / "data_files" / f"flashscore_results_{year}.csv"
    if not fs_csv.exists():
        print(f"[fs-supplement] {fs_csv.name} not found — skipping "
              "(run scraper_flashscore.py first)")
        return
    fs_df = pd.read_csv(fs_csv, low_memory=False)
    if fs_df.empty:
        print(f"[fs-supplement] {fs_csv.name} is empty — skipping")
        return

    # ATP singles only (plus challengers); never doubles/teams draws.
    if "fs_category" in fs_df.columns:
        cat = fs_df["fs_category"].astype(str).str.upper()
        keep = (
            (cat.str.startswith("ATP", na=False)
             | cat.str.contains("CHALLENGER", na=False))
            & ~cat.str.contains("DOUBLES", na=False)
            & ~cat.str.contains("MIX", na=False)
        )
    else:
        # older scrape format without the category column: filter by level
        keep = ~fs_df["tourney_level"].astype(str).isin(["I", "E"])
    fs_df = fs_df[keep].copy()
    if fs_df.empty:
        print(f"[fs-supplement] No ATP singles rows for {year} — skipping")
        return

    fs_df["tourney_date"] = pd.to_numeric(fs_df["tourney_date"], errors="coerce")
    fs_df = fs_df[fs_df["tourney_date"].notna()].copy()

    name_to_id, lastname_to_id = _build_name_lookups()
    _resolve_id = _make_id_resolver(name_to_id, lastname_to_id)

    level = fs_df["tourney_level"].astype(str)
    splits = (
        (f"{year}.csv",             fs_df[level != "C"]),
        (f"{year}_challenger.csv",  fs_df[level == "C"]),
    )
    for tml_name, rows_all in splits:
        if rows_all.empty:
            continue
        tml_path = TML_DATA / tml_name
        if not tml_path.exists():
            # TML hasn't published this year's file yet (new-year lag). Seed
            # it with the scraped rows so the model isn't blind to the
            # opening weeks of the season; TML's canonical file replaces it
            # wholesale the day they publish, and the supplement then only
            # fills whatever is newer than their ingest.
            print(f"[fs-supplement] {tml_name} not published yet — "
                  f"seeding with {len(rows_all)} scraped rows")
            tml_df = pd.DataFrame(columns=["tourney_date"])
            tml_max = 0
        else:
            tml_df = pd.read_csv(tml_path, low_memory=False)
            tml_df["tourney_date"] = pd.to_numeric(tml_df["tourney_date"], errors="coerce")
            tml_max_date = int(tml_df["tourney_date"].max()) if not tml_df.empty else 0
        # >= rather than > : a supplement-seeded year file can hold a
        # partial day at its max date; the ID dedup in _resolve_and_append
        # prevents re-adding matches that are already there.
        new_rows = rows_all[rows_all["tourney_date"] >= tml_max_date].copy()
        if new_rows.empty:
            print(f"[fs-supplement] No new rows for {tml_name} "
                  f"(scrape max {int(rows_all['tourney_date'].max())} < TML max {tml_max_date})")
            continue
        _resolve_and_append(tml_path, tml_df, new_rows, _resolve_id,
                            source="fs-supplement")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--year", type=int, default=None,
                        help="Year to refresh (default: current year)")
    parser.add_argument("--full", action="store_true",
                        help="Re-download all 111 files")
    parser.add_argument("--supplement", action="store_true",
                        help="After TML update, fill the TML lag gap with tennis-data.co.uk "
                             "and Flashscore results")
    args = parser.parse_args()
    year = args.year or datetime.date.today().year
    update(year=year, full=args.full)
    if args.supplement:
        # tennis-data.co.uk supplement (frozen at Nov 2026 as of Jan 2027;
        # kept for when/if the site resumes publishing)
        supplement_from_tennis_data_co_uk(year=year)
        if _needs_prev_year(year):
            supplement_from_tennis_data_co_uk(year=year - 1)
        # Flashscore supplement: the fresher source for the TML lag gap
        supplement_from_flashscore(year=year)
        if _needs_prev_year(year):
            supplement_from_flashscore(year=year - 1)
