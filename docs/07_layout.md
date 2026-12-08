# React Dashboard Layout

The dashboard opens on Tournament Hub. The tab bar preserves the active section
when a visitor opens a detail panel or downloads a table. Copying the page URL
shares the selected top-level tab.

| Tab | Controls and outputs |
|---|---|
| Tournament Hub | Weekly fixtures, seed and model comparisons, draw entrants and surface selection, Monte Carlo results, projected paths, fatigue, and champion profiles |
| Betting Lab | Edge threshold, exact scoring and set markets, retirement scenarios, between-set score states, price history, paper bets, and CLV |
| Intelligence | Official rank versus Elo, Race to Finals, rising stars, Grand Slam form, player comparison, upsets, surface switches, and veteran trajectories |
| Today's ATP | Filterable matches, captured scores, Elo, odds, a second-opinion forecast, and high-confidence picks |
| Today's WTA | Match schedule, captured scores, provider probabilities when available, and odds |
| Prediction Backlog | Accuracy and tier charts, filters for correct and incorrect results, and high-confidence forecasts |
| Match Prediction | Searchable player selections, surface, win probability, confidence meter, and Elo comparison |
| Player Analysis | Ranking history, surface splits, recent results, tournament history, and head-to-head records and forecasts |
| Elo Rankings | Official ATP snapshot, overall and surface leaderboards, and surface comparison |
| Match Explorer | Year, surface, tournament level, and player filters, historical forecasts, and model-to-market edge |
| Model Stats | Accuracy, AUC, Brier score, log loss, feature importance, calibration, ROC, and training metadata |

[Shared controls](../web/src/ui.jsx) include searchable selects, tables with sort
and CSV export, expandable panels, and interactive Plotly charts. The dashboard
uses [shared styles](../web/src/style.css) for tabs, confidence tiers, fixture cards,
and responsive layout.

The [React entry point](../web/src/main.jsx) loads the published data on demand.
GitHub Actions captures provider data once daily. Schedule tabs show the capture
time and the Match Explorer shows the historical results date range. Predictions,
draw simulations, and scoring controls run in the browser against that build.
