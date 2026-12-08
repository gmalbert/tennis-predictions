# Bzzoiro Tennis API — Integration Analysis & Implementation

> Status: Completed. Bzzoiro integration guidance matches the existing `bzzoiro_api.py` client in the repo.
>
## Overview

[Bzzoiro Sports Data](https://tennis.bzzoiro.com/) provides a **free, unlimited** REST API
for tennis data. The `BZZOIRO_KEY` is already in `.env`. This document covers:

1. What the API offers  
2. How it compares with and supplements the existing stack  
3. Specific gaps it fills  
4. Recommended features to build  
5. Complete implementation code (`bzzoiro_api.py`)

---

## 1. Endpoint Reference

| Endpoint | Cache TTL | Key Notes |
|---|---|---|
| `GET /api/tournaments/` | 5 min | Filter by `circuit` (ATP/WTA) and `category` |
| `GET /api/players/` | 5 min | 4,700+ players; filter by gender, country, name search |
| `GET /api/matches/` | 2 min | Date range, tournament, player, status (`scheduled`/`live`/`finished`) |
| `GET /api/live/` | **30 sec** | Live scores with current set, game score, serving player |
| `GET /api/predictions/` | 2 min | ML win probs, confidence, expected sets/games, over/under games |
| `GET /api/rankings/` | 5 min | ATP/WTA rankings; historical by date; limit with `?top=N` |

**Base URL:** `https://tennis.bzzoiro.com/api/`  
**Auth:** `Authorization: Token BZZOIRO_KEY` header  
**Pagination:** 50 results/page; follow `next` URL or use `?page=N`  
**Price:** 100% free, unlimited requests, no credit card

---

## 2. Current API Stack vs. Bzzoiro

| Capability | Current Stack | Bzzoiro | Verdict |
|---|---|---|---|
| Today's ATP schedule | Matchstat RapidAPI (500 calls/month) | `/api/matches/?status=scheduled` (unlimited) | **Replace with Bzzoiro as primary** |
| Match odds | Matchstat RapidAPI, The Odds API | `/api/matches/` includes `odds_player1/2` | Bzzoiro as fallback when Matchstat is down |
| Live scores (game level) | Not available | `/api/live/` — game score, serving player, 30 sec TTL | **New capability** |
| WTA matches | Not implemented | `/api/matches/` covers ATP + WTA | **New capability** |
| External ML predictions | None | `/api/predictions/` — win %, confidence, expected games | **New capability** (calibration) |
| Current rankings | Only our ELO | `/api/rankings/?type=ATP&top=200` | **Supplement** |
| Historical rankings | Not available | `/api/rankings/?date=YYYY-MM-DD` | **New capability** |
| Player profiles (searchable) | Sackmann `atp_players.csv` (static) | `/api/players/?search=...` (live) | **Supplement** |
| Tournament catalog | None | `/api/tournaments/` | **New capability** |
| Match stats (aces, DFs) | Sackmann files (historical only) | `/api/matches/` per-match serve stats | Limited coverage, but useful for recent |

---

## 3. Gaps Filled

### 3a. Live scores at daily capture
`/api/live/` returns all currently live matches with:
- Current set number, current game score (`"40-30"`), tiebreak score  
- Serving player indicator (1 or 2)  
- Running set scores  
- 30-second server cache — safe to poll

This enables a **real-time live scores ticker** in the Today's Matches tab. The existing tab
shows all matches as "upcoming" because Matchstat only returns upcoming fixtures.

### 3b. WTA coverage
Nothing in the current stack tracks WTA. Bzzoiro's `matches`, `live`, `rankings`, and
`predictions` endpoints all cover WTA. The `circuit` query param on tournaments lets you
filter `WTA` specifically.

### 3c. Budget pressure on Matchstat (500 calls/month)
With Bzzoiro unlimited, the smart strategy is:
- Use **Bzzoiro as the primary schedule/fixture source** (unlimited)
- Reserve Matchstat calls for its H2H endpoint (not available in Bzzoiro)
- Fall back to Matchstat odds only when Bzzoiro odds are absent

### 3d. External prediction as a cross-check
`/api/predictions/` returns Bzzoiro's own ML confidence, win probabilities, expected total
sets and games, and over/under lines. This is useful for:
- Comparing our ELO-based model against an independent signal  
- Displaying a "consensus" probability (average of our model + Bzzoiro)  
- Identifying high-divergence matches (our model disagrees strongly with Bzzoiro → flag for review)

### 3e. Live ATP/WTA rankings
`/api/rankings/?type=ATP&top=200` gives the current official ATP ranking (points + rank)
which can replace or verify `atp_rankings_current.csv` from the Sackmann repo (updated only
when git pull runs).

---

## 4. Recommended Features

| Priority | Feature | Bzzoiro Endpoint | Notes |
|---|---|---|---|
| 🔴 High | Live score ticker in Today's Matches tab | `/api/live/` | Real-time; 30 s TTL; new UI |
| 🔴 High | Replace Matchstat as schedule source | `/api/matches/?status=scheduled` | Eliminates 500/month budget risk |
| 🟠 Medium | WTA schedule tab | `/api/matches/`, `/api/live/` | Parallel to existing ATP view |
| 🟠 Medium | Bzzoiro predictions overlay | `/api/predictions/` | Second-opinion panel per match |
| 🟠 Medium | Live ATP rankings sidebar / ELO Rankings tab | `/api/rankings/` | Replace static CSV with live data |
| 🟡 Low | Player search in Player Analysis tab | `/api/players/?search=` | Live lookup for players not in parquet |
| 🟡 Low | Tournament browser | `/api/tournaments/` | Navigate by surface/category |
| 🟡 Low | Historical ranking lookup | `/api/rankings/?date=` | Feature: rank at tournament date |

---

## 5. Client and credentials

[bzzoiro_api.py](../bzzoiro_api.py) handles requests, pagination, and local provider
caches. Set BZZOIRO_KEY in the project .env for local pulls or in GitHub Actions
secrets for the daily workflow.

## 6. Dashboard integration

[scripts/export_web_snapshot.py](../scripts/export_web_snapshot.py) captures Bzzoiro
weekly fixtures, ATP and WTA scores, and official ATP rankings in the daily GitHub
Actions job. Matchstat remains the primary ATP fixture and price source. Bzzoiro
provides the ATP fixture fallback and a second-opinion prediction on matched
fixtures. The WTA fixtures come from the Live Tennis API with an ESPN fallback.

The exporter publishes the display-ready data as feeds.json. The
[ATP and WTA schedule tabs](../web/src/schedule.jsx) show the scores and schedules
as of capture. [The Elo Rankings tab](../web/src/reports.jsx) shows the official
ATP rankings alongside historical model Elo.
