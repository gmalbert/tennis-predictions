#!/usr/bin/env bash
# Cloudflare Pages/Workers connected-build entry point.
#
# The nightly GitHub workflow (update_data.yml) fetches all provider data and
# commits it to main, including web/public/snapshot/feeds.json. This build
# therefore runs completely offline: it regenerates every derived snapshot from
# the committed feature store, model, and backlog, verifies Python/JS model
# parity, and bundles the static dashboard. No provider APIs, API keys, or
# other secrets are used here.
set -euo pipefail

python3 -m pip install --quiet --disable-pip-version-check -r requirements-web.txt
python3 -m scripts.export_web_snapshot --require-model --keep-feeds --verify-model web/.parity.json
npm ci --prefix web --no-audit --no-fund
npm test --prefix web
npm run build --prefix web
