import { useDeferredValue, useMemo, useState } from 'react'
import { Alert, Caption, Chart, Columns, Expander, Footer, Metric, MultiSelect, Range, Select,
  SurfaceColors, Table, Tabs, Wait, count, fix, pct, titleCase, useSnapshot } from './ui.jsx'

const courts = ['Hard', 'Clay', 'Grass', 'Carpet']
const rankViews = ['Overall ELO', 'Surface ELO', 'Surface Comparison']
const displayElo = { elo: 'ELO', date: 'Last match' }

function quantile(sorted, fraction) {
  const position = (sorted.length - 1) * fraction
  const index = Math.floor(position)
  return sorted[index] + (position - index) * ((sorted[index + 1] ?? sorted[index]) - sorted[index])
}

export function EloRankings({ rankings, rankingsError, feeds, feedError }) {
  const [top, setTop] = useState(30)
  const [officialTop, setOfficialTop] = useState(100)
  const [tab, setTab] = useState(0)
  const [surface, setSurface] = useState('Hard')
  const overall = rankings?.elo ?? []
  const official = (feeds?.rankings ?? []).slice(0, officialTop)
  const surfacePlayers = rankings?.surface_elo?.[surface] ?? []
  const bars = overall.slice(0, Math.min(top, 20))
  const eloValues = bars.map((row) => row.elo)
  const sorted = [...eloValues].reverse()
  const upper = quantile(sorted, .75)
  const middle = quantile(sorted, .50)
  const compare = useMemo(() => {
    if (!rankings?.surface_elo) return []
    return ['Clay', 'Grass', 'Hard'].map((court) => {
      const byPlayer = new Map((rankings.surface_elo[court] ?? []).map((row) => [row.player, row]))
      const rows = overall.slice(0, 10).map((row) => byPlayer.get(row.player)).filter((row) => row?.elo != null)
      return { type: 'bar', name: court, x: rows.map((row) => row.player),
        y: rows.map((row) => row.elo), marker: { color: SurfaceColors[court] } }
    })
  }, [rankings, overall])
  return <>
    <h2>📊 ELO Rankings</h2>
    <Expander label="🌐 Live Official ATP Rankings">
      <Range label="Show top N" min={10} max={200} step={10} value={officialTop} onChange={setOfficialTop} />
      {!feeds ? <Wait error={feedError} /> : official.length ? <>
        <Caption>Official ATP rankings · {count(official.length)} players</Caption>
        <Table name="Official ATP rankings" columns={['Rank', 'Player', 'Country', 'Points']} rows={official} height={600} />
      </> : <Alert>Live rankings unavailable.</Alert>}
    </Expander>
    <Expander label="What is ELO and how should I interpret it?">
      <p><strong>ELO</strong> is a rating system originally developed for chess and used across sports to quantify skill. It is named after its creator, Arpad Elo. Every player starts at 1500 and gains or loses points after each match based on the expected outcome. Beating a stronger opponent yields a larger increase, while losing to a weaker player causes a bigger drop.</p>
      <ul>
        <li>A higher ELO indicates a better performer. A gap of about 200 points corresponds to roughly a 75% win probability.</li>
        <li>Surface-specific ELOs (hard, clay, grass) reflect a player’s strength on each court type.</li>
        <li>Use ELO with market odds and other features when evaluating matches. It represents the model’s baseline before accounting for betting lines or recent form.</li>
      </ul>
      <p>The ratings shown here are the player’s <strong>pre-match ELO</strong>, which is directly comparable to pre-match odds.</p>
    </Expander>
    {!rankings ? <Wait error={rankingsError} /> : <>
      <Range label="Show top N players" min={10} max={100} step={5} value={top} onChange={setTop} />
      <Tabs nested labels={rankViews} selected={tab} onChange={setTab} />
      <div className="stack" role="tabpanel" aria-label={rankViews[tab]}>
        {tab === 0 && <Columns sizes={[2, 1]}>
          <Table name="Overall ELO" rows={overall.slice(0, top)} columns={overall[0] && Object.hasOwn(overall[0], 'country') ? ['player', 'country', 'elo', 'date'] : ['player', 'elo', 'date']} index labels={displayElo} />
          {bars.length > 0 && <Chart label="Top overall ELO" traces={[{ type: 'bar', x: eloValues, y: bars.map((row) => row.player),
            orientation: 'h', marker: { color: eloValues.map((value) => value >= upper ? '#059669' : value >= middle ? '#1f77b4' : '#9ca3af') },
            text: eloValues.map(String), textposition: 'outside',
          }]} layout={{ yaxis: { autorange: 'reversed', automargin: true }, xaxis: { range: [Math.min(...eloValues) - 50, Math.max(...eloValues) + 80] },
            height: Math.max(300, bars.length * 28), margin: { l: 20, r: 48, t: 10, b: 25 } }} />}
        </Columns>}
        {tab === 1 && <><Select label="Surface" options={courts} value={surface} onChange={setSurface} />
          <Table name="Surface ELO" rows={surfacePlayers.slice(0, top)} columns={['player', 'elo']} index labels={displayElo} height={600} /></>}
        {tab === 2 && <><h4>Surface ELO Comparison — Top 10</h4><Chart label="Surface ELO Comparison — Top 10" traces={compare}
          layout={{ barmode: 'group', yaxis: { title: { text: 'ELO' } }, legend: { orientation: 'h', y: 1.05 }, height: 380, margin: { l: 60, r: 12, t: 36, b: 65 } }} /></>}
      </div>
    </>}
    <Footer />
  </>
}

const levelLabels = { G: 'Grand Slam (G)', M: 'Masters (M)', A: 'ATP 500 (A)', B: 'ATP 250 (B)', C: 'Challenger (C)', F: 'Finals (F)' }
const explorerColumns = ['tourney_date', 'tourney_name', 'surface', 'tourney_level', 'round', 'winner_name', 'loser_name',
  'elo_pre_w', 'elo_pre_l', 'winner_rank', 'loser_rank', 'rank_diff', 'recent_win_rate_w', 'recent_win_rate_l', 'mkt_prob_w']
const modelColumns = ['model_prob_w', 'edge_w']
const labels = { ...Object.fromEntries(explorerColumns.map((key) => [key, titleCase(key)])),
  tourney_date: 'Date', elo_pre_w: 'Elo Winner', elo_pre_l: 'Elo Loser', rank_diff: 'Rank diff',
  recent_win_rate_w: 'Form (W)', recent_win_rate_l: 'Form (L)', mkt_prob_w: 'Mkt prob', model_prob_w: 'Model prob', edge_w: 'Edge',
}
const formats = { elo_pre_w: fix, elo_pre_l: fix, rank_diff: fix, recent_win_rate_w: (v) => fix(v, 2), recent_win_rate_l: (v) => fix(v, 2),
  mkt_prob_w: (v) => fix(v, 3), model_prob_w: (v) => fix(v, 3), edge_w: (v) => fix(v, 3) }

function filteredEdge(rows) {
  const weights = new Map()
  for (const row of rows) {
    if (row.edge_w == null) continue
    const key = row.tourney_date.slice(0, 7)
    const [sum, samples] = weights.get(key) ?? [0, 0]
    weights.set(key, [sum + row.edge_w, samples + 1])
  }
  if (!weights.size) return []
  const dates = rows.map((row) => row.tourney_date.slice(0, 7)).sort()
  const [firstYear, firstMonth] = dates[0].split('-').map(Number)
  const [lastYear, lastMonth] = dates.at(-1).split('-').map(Number)
  const first = firstYear * 12 + firstMonth - 1
  const last = lastYear * 12 + lastMonth - 1
  return Array.from({ length: last - first + 1 }, (_, offset) => {
    const month = first + offset
    const date = new Date(Date.UTC(Math.floor(month / 12), month % 12 + 1, 0)).toISOString().slice(0, 10)
    const sample = weights.get(date.slice(0, 7))
    return [date, sample ? sample[0] / sample[1] : null]
  })
}

function playerFilter(query) {
  if (!query) return () => true
  try {
    const pattern = new RegExp(query, 'i')
    return (name) => pattern.test(name)
  } catch {
    const value = query.toLowerCase()
    return (name) => name.toLowerCase().includes(value)
  }
}

function ReadyExplorer({ index, history, prediction, modelError }) {
  const pick = (accessor) => [...new Set(history.map(accessor).filter(Boolean))].sort()
  const [options] = useState(() => ({
    years: pick((row) => row.tourney_date.slice(0, 4)).reverse(),
    surfaces: pick((row) => row.surface),
    levels: pick((row) => row.tourney_level),
  }))
  const [years, setYears] = useState(options.years.slice(0, 2))
  const [surfaces, setSurfaces] = useState(options.surfaces)
  const [levels, setLevels] = useState(options.levels)
  const [query, setQuery] = useState('')
  const [includeModel, setIncludeModel] = useState(false)
  const deferredQuery = useDeferredValue(query)
  const explorer = useMemo(() => {
    const matchesPlayer = playerFilter(deferredQuery)
    return history.filter((row) => (!years.length || years.includes(row.tourney_date.slice(0, 4)))
      && (!surfaces.length || surfaces.includes(row.surface))
      && (!levels.length || levels.includes(row.tourney_level))
      && (matchesPlayer(row.winner_name) || matchesPlayer(row.loser_name)))
  }, [history, years, surfaces, levels, deferredQuery])
  const probabilityCache = useMemo(() => new Map(), [prediction])
  const deferredExplorer = useDeferredValue(explorer)
  const results = useMemo(() => {
    if (!includeModel || !prediction) return deferredExplorer
    return deferredExplorer.map((row) => {
      const key = JSON.stringify([row.winner_name, row.loser_name, row.surface])
      if (!probabilityCache.has(key)) probabilityCache.set(key,
        prediction(row.winner_name, row.loser_name, row.surface || 'Hard'))
      const probability = probabilityCache.get(key)
      return { ...row, model_prob_w: probability, edge_w: row.mkt_prob_w == null ? null : probability - row.mkt_prob_w }
    })
  }, [deferredExplorer, includeModel, prediction, probabilityCache])
  const series = includeModel && prediction ? filteredEdge(results) : []
  const shown = [...(includeModel ? results : explorer)].sort((a, b) => b.tourney_date.localeCompare(a.tourney_date)).slice(0, 500)
  return <>
    <p><strong>{count(index.history_count)} matches</strong> · {index.history_start} to {index.history_end} · <strong>{count(index.market_count)}</strong> rows with market odds</p>
    <Columns>
      <MultiSelect label="Year" options={options.years} value={years} onChange={setYears} />
      <MultiSelect label="Surface" options={options.surfaces} value={surfaces} onChange={setSurfaces} />
      <MultiSelect label="Level" options={options.levels} value={levels} onChange={setLevels} format={(key) => levelLabels[key] ?? key} />
      <label className="field">Player name contains<input type="search" value={query} onChange={(event) => setQuery(event.target.value)} /></label>
    </Columns>
    <Caption>{count(explorer.length)} matches match filters</Caption>
    {index.model_available && <label className="check" title="Filter the results to reduce computation time.">
      <input type="checkbox" checked={includeModel} onChange={(event) => setIncludeModel(event.target.checked)} />Compute model probabilities and edge for these matches</label>}
    {includeModel && !prediction && <Wait error={modelError} />}
    {includeModel && explorer.length > 5000 && <Alert kind="warning">Applying the model to more than 5,000 rows. This may take a moment.</Alert>}
    {series.length > 0 && <><h4>Average model–market edge (winner) over time</h4>
      <Chart label="Average model–market edge (winner) over time" traces={[{ type: 'scatter', mode: 'lines', x: series.map(([date]) => date),
        y: series.map(([, edge]) => edge), line: { color: '#1e88e5' } }]} layout={{ height: 300, yaxis: { tickformat: '.0%' } }} /></>}
    <Table name="Historical match data" rows={shown} columns={includeModel && prediction ? [...explorerColumns, ...modelColumns] : explorerColumns}
      labels={labels} formats={formats} height={600} />
    <Footer />
  </>
}

export function MatchExplorer(props) {
  const { data, error } = useSnapshot('history.json')
  return <><h2>Historical Match Data (2020 – present)</h2>
    {data ? <ReadyExplorer {...props} history={data} /> : <Wait error={error} />}</>
}

const explainFeature = 'Feature importance for Random Forest measures how much each feature reduces impurity (Gini) across all decision trees. Higher values mean the feature is more influential in predicting match outcomes. ELO-based features encode cumulative historical performance. Rank adds a short-term signal.'
const featureLabels = {
  elo_diff: 'Overall ELO diff', surface_elo_diff: 'Surface ELO diff', total_elo_diff: 'Total ELO diff',
  h2h_diff: 'Head-to-head diff', form_diff: 'Recent form diff', rank_diff: 'ATP rank diff',
  height_diff: 'Height diff (cm)', age_diff: 'Age diff (yrs)',
}
const chartLine = { color: '#1f77b4', width: 2 }
const diagonal = (name) => ({ type: 'scatter', mode: 'lines', x: [0, 1], y: [0, 1], name, line: { color: 'grey', dash: 'dash', width: 1 } })
const signed = (value, digits) => (value >= 0 ? '+' : '') + fix(value, digits)

function StatDelta({ label, value, baseline, digits, percentage = false, inverse = false, help }) {
  const diff = value == null ? null : value - (baseline ?? 0)
  return <Metric label={label} value={percentage ? pct(value, digits) : fix(value, digits)}
    direction={diff < 0 ? 'down' : 'up'} inverse={inverse} help={help}
    delta={diff == null ? null : (percentage ? signed(diff * 100, 1) + '%' : signed(diff, digits)) + ' vs ELO baseline'} />
}

export function ModelStats() {
  const { data: md, error } = useSnapshot('model-stats.json')
  if (!md) return <><h2>Prediction Model Statistics</h2><Wait error={error} /></>
  const base = md.elo_baseline ?? {}
  const metrics = Object.entries({ ...(md.elo_baseline ? { 'ELO Baseline': base } : {}), ...md.all_metrics })
  const fi = [...(md.feature_importances ?? [])].sort((a, b) => a.importance - b.importance)
  const cal = md.calibration_data
  const roc = md.roc_data
  return <>
    <h2>Prediction Model Statistics</h2>
    {!md.model_name ? <Alert kind="warning">No trained model found. Run <code>python train.py</code> to train the model first.</Alert> : <>
      <p><strong>Best model: {md.model_name}</strong> — test set: {md.test_year ?? 2025}+ ({count(md.test_rows)} matches)</p>
      <Columns>
        <StatDelta label="Accuracy" value={md.accuracy} baseline={base.accuracy} digits={1} percentage help="% of match winners correctly predicted (test set)" />
        <StatDelta label="AUC-ROC" value={md.auc} baseline={base.auc} digits={3} help="Area Under ROC Curve — 0.5 = random, 1.0 = perfect" />
        <StatDelta label="Brier Score" value={md.brier} baseline={base.brier} digits={4} inverse help="Probability calibration: lower = better (0.25 = random)" />
        <StatDelta label="Log Loss" value={md.log_loss} baseline={base.log_loss} digits={4} inverse help="Log loss — lower = better; penalises confident wrong predictions" />
      </Columns>
      <hr />
      <Columns>
        <div className="stack"><h4>Feature Importances</h4>
          {fi.length ? <>
            <Chart label="Feature Importances" traces={[{ type: 'bar', orientation: 'h', x: fi.map((row) => row.importance),
              y: fi.map((row) => featureLabels[row.feature] ?? row.feature), marker: { color: '#1f77b4' },
              text: fi.map((row) => fix(row.importance, 3)), textposition: 'outside' }]}
              layout={{ height: 340, yaxis: { automargin: true }, xaxis: { title: { text: 'Importance' } }, margin: { l: 20, r: 42, t: 10, b: 42 } }} />
            <Expander label="What is feature importance?"><p>{explainFeature}</p></Expander>
          </> : <Alert>Feature importances aren’t available for this model type.</Alert>}
        </div>
        <div className="stack"><h4>Calibration Curve</h4>
          {cal ? <>
            <Chart label="Calibration Curve" traces={[diagonal('Perfect calibration'),
              { type: 'scatter', mode: 'lines+markers', x: cal.mean_predicted_value, y: cal.fraction_of_positives,
                name: md.model_name, line: chartLine, marker: { size: 7 } }]} layout={{
              height: 340, xaxis: { title: { text: 'Mean predicted probability' }, range: [0, 1] },
              yaxis: { title: { text: 'Fraction of positives' }, range: [0, 1] },
              legend: { x: .02, y: .98 }, margin: { l: 62, r: 12, t: 10, b: 55 },
            }} />
            <Expander label="How to read the calibration curve"><p>A perfectly calibrated model follows the dashed diagonal. When it assigns a 70% chance of winning, those players win 70% of the time. Points above the diagonal indicate under-confidence. Points below indicate over-confidence. Calibration matters when comparing model probabilities with market odds.</p></Expander>
          </> : <Alert>Calibration data wasn’t stored. Run <code>python train.py</code>.</Alert>}
        </div>
      </Columns>
      <hr />
      <h4>ROC Curve</h4>
      {roc && <Chart label="ROC Curve" traces={[diagonal('Random baseline'), {
        type: 'scatter', mode: 'lines', x: roc.fpr, y: roc.tpr, name: md.model_name + ' (AUC=' + fix(roc.auc, 3) + ')',
        fill: 'tozeroy', fillcolor: 'rgba(31,119,180,.15)', line: chartLine,
      }]} layout={{ height: 380, xaxis: { title: { text: 'False Positive Rate' }, range: [0, 1] },
        yaxis: { title: { text: 'True Positive Rate' }, range: [0, 1.02] }, legend: { x: .55, y: .1 }, margin: { l: 62, r: 12, t: 10, b: 55 } }} />}
      <hr />
      <h4>All Models vs ELO Baseline</h4>
      {metrics.length > 0 && <Table name="All Models vs ELO Baseline" rows={metrics.map(([name, item]) => ({
        Model: name, Accuracy: item.accuracy, 'AUC-ROC': item.auc, 'Brier ↓': item.brier, 'Log Loss ↓': item.log_loss,
      }))} formats={{ Accuracy: (v) => pct(v, 2), 'AUC-ROC': (v) => fix(v, 3), 'Brier ↓': (v) => fix(v, 4), 'Log Loss ↓': (v) => fix(v, 4) }} />}
      <hr />
      <Columns><Caption><strong>Trained:</strong> {md.train_date?.slice(0, 10) ?? 'unknown'}</Caption>
        <Caption><strong>Train rows:</strong> {count(md.train_rows)}</Caption><Caption><strong>Test rows:</strong> {count(md.test_rows)}</Caption>
        <Caption><strong>Test year:</strong> {md.test_year ?? '—'}+</Caption></Columns>
    </>}
    <Footer />
  </>
}

