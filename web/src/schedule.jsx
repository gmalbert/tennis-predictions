import { useMemo, useState } from 'react'
import { Alert, Caption, Chart, Columns, Footer, Metric, Pills, Wait, count, fix, pct, useSnapshot } from './ui.jsx'

export function describeSurface(value) {
  if (!value || value === 'None') return '—'
  const surface = value.toLowerCase().replace('i.', '').trim()
  return ['Hard', 'Clay', 'Grass'].find((name) => surface.includes(name.toLowerCase()))
    ?? value.trim().toLowerCase().replace(/\b\w/g, (letter) => letter.toUpperCase())
}

export function groupTournaments(matches) {
  const groups = new Map()
  for (const match of matches) {
    const name = match.tournament || 'Unknown Tournament'
    if (!groups.has(name)) groups.set(name, [])
    groups.get(name).push(match)
  }
  return [...groups.entries()]
}

export function marketProbability(a, b) {
  return Number(a) > 1 && Number(b) > 1 ? (1 / a) / (1 / a + 1 / b) : null
}

const firstPrice = (...values) => values.map(Number).find((value) => Number.isFinite(value) && value > 1)

const snapshotTime = (value) => new Intl.DateTimeFormat('en-US',
  { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' }).format(new Date(value))

function enrich(match, isATP, rankings, prediction) {
  const p1 = match.player1_name
  const p2 = match.player2_name
  const a = firstPrice(match.odds_p1, match.api_p1_odds, match.fs_p1_odds)
  const b = firstPrice(match.odds_p2, match.api_p2_odds, match.fs_p2_odds)
  const displayA = isATP ? firstPrice(match.odds_p1, match.fs_p1_odds) : a
  const displayB = isATP ? firstPrice(match.odds_p2, match.fs_p2_odds) : b
  const market = marketProbability(a, b)
  const surface = describeSurface(match.surface)
  const rating1 = Object.hasOwn(rankings, p1) ? rankings[p1].elo : null
  const rating2 = Object.hasOwn(rankings, p2) ? rankings[p2].elo : null
  const status = ['live', 'soon'].includes(match.status) ? match.status : 'upcoming'
  const prob = isATP
    ? (prediction && surface !== '—' && (rating1 != null || rating2 != null) ? prediction(p1, p2, surface, market) : market)
    : (match.bzz_prob_p1 ?? market)
  const flashscoreDisplay = !firstPrice(match.odds_p1) && (isATP || !firstPrice(match.api_p1_odds))
    && firstPrice(match.fs_p1_odds) != null
  return { ...match, status, rating1, rating2, a: displayA, b: displayB, prob, surfaceLabel: surface, flashscoreDisplay }
}

const favorite = (row) => row.prob >= .5 ? row.player1_name : row.player2_name
const confidence = (row) => Math.max(row.prob, 1 - row.prob)
const tierColor = (value) => value >= .75 ? 'high' : value >= .65 ? 'medium' : 'low'
const statusOptions = ['All', '🔴 Live', '🟠 Soon', '🟢 Upcoming']
const backlogOptions = ['All', '✓ Correct', '✗ Wrong', 'High Conf Only']
const tierLabels = ['Low (<65%)', 'Medium (65–75%)', 'High (≥75%)']
const tierColors = ['#9ca3af', '#d97706', '#059669']

function LiveTicker({ rows }) {
  if (!rows.length) return null
  return <>
    <h3>🔴 Live at snapshot</h3>
    <div className="match-list">{rows.map((row, i) => <div className="match-card" key={i}>
      <span><strong>{row.is_serving_p1 === true && '🎾 '}{row.player1 ?? 'P1'}</strong> {row.player1_sets ?? 0} – {row.player2_sets ?? 0} <strong>{row.is_serving_p1 === false && '🎾 '}{row.player2 ?? 'P2'}</strong></span>
      <span className="live-label">LIVE AT SNAPSHOT</span>
      <small>{row.current_game_p1 != null && row.current_game_p1 !== '' && row.current_game_p2 != null && row.current_game_p2 !== ''
        ? row.current_game_p1 + '-' + row.current_game_p2 : ''}</small>
    </div>)}</div>
    <hr />
  </>
}

function MatchCard({ row, atp }) {
  const label = atp && row.status === 'live' ? 'LIVE AT SNAPSHOT' : atp && row.status === 'soon' ? 'SOON AT SNAPSHOT' : row.round || (atp ? 'Upcoming' : '')
  const known = row.prob != null
  const certainty = known ? confidence(row) : 0
  return <div className="stack match-summary">
    <div className="match-card">
      <span><span className={'status-dot status-' + (atp ? row.status : 'upcoming')} aria-hidden="true" />
        <strong>{row.player1_name}</strong> vs <strong>{row.player2_name}</strong>
        <small>{atp && row.rating1 != null && row.rating2 != null && <> · ELO {fix(row.rating1)} vs {fix(row.rating2)}</>}
          {row.a && row.b && <> · {fix(row.a, 2)} / {fix(row.b, 2)}</>}</small>
      </span>
      <span><span className={'prediction-' + tierColor(certainty)}>{!known ? 'no prediction' : certainty < .65 ? 'skip'
        : favorite(row) + ' ' + pct(certainty, 0) + (certainty >= .75 ? ' ✅' : '')}</span> <small className="muted">{label}</small></span>
    </div>
    {row.bzz_prob_p1 != null && row.bzz_confidence != null && <Caption>🤖 Bzzoiro: {row.player1_name} {pct(row.bzz_prob_p1, 0)} · confidence {pct(row.bzz_confidence, 0)}
      {row.bzz_expected_sets ? ' · ' + fix(row.bzz_expected_sets, 1) + ' sets' : null}
      {row.bzz_expected_games ? ' / ' + fix(row.bzz_expected_games, 1) + ' games' : null}</Caption>}
    {row.flashscoreDisplay && row.fs_p1_odds && row.fs_p2_odds && <Caption>📊 Flashscore{row.fs_bookmaker ? ' (' + row.fs_bookmaker + ')' : ''}: {fix(row.a, 2)} / {fix(row.b, 2)}</Caption>}
  </div>
}

export function Schedule({ circuit, feeds, feedError, rankings, prediction }) {
  const [status, setStatus] = useState('All')
  const [slip, setSlip] = useState(false)
  const isATP = circuit === 'atp'
  const today = new Date()
  const dateText = new Intl.DateTimeFormat('en-US', { weekday: 'long', month: 'long', day: '2-digit', year: 'numeric' })
    .format(today).replace(/, (\d{4})$/, ' $1')
  const data = feeds?.[circuit] ?? []
  const matches = useMemo(() => data.filter((row) => row.player1_name && row.player2_name)
    .map((row) => enrich(row, isATP, rankings?.players ?? {}, prediction)), [data, isATP, rankings, prediction])
  const subset = status === 'All' ? matches : matches.filter((match) => match.status === status.split(' ').at(-1).toLowerCase())
  const groups = groupTournaments(subset)
  const high = matches.filter((row) => row.prob != null && confidence(row) >= .75)
  return <>
    <h2>{circuit.toUpperCase()} · {dateText}</h2>
    {!feeds && <Wait error={feedError} />}
    {feeds?.online && <Caption>Daily score and schedule snapshot · {snapshotTime(feeds.generated_at)}.</Caption>}
    {!isATP && matches.length > 0 && <Caption>Schedule source: {matches[0].source ?? 'WTA schedule feed'}</Caption>}
    {isATP && feeds?.errors.includes('Matchstat') && <Alert kind="warning">Live ATP odds are temporarily unavailable. Cached analytics remain available.</Alert>}
    <LiveTicker rows={feeds?.['live_' + circuit] ?? []} />
    {feeds && !matches.length && <Alert>No upcoming {circuit.toUpperCase()} singles matches found for today, or API unavailable.</Alert>}
    {matches.length > 0 && <>
      {isATP ? <>
        <Columns><Metric label="Total Matches" value={matches.length} /><Metric label="🔴 Live" value={matches.filter((row) => row.status === 'live').length} />
          <Metric label="🟠 Starting Soon" value={matches.filter((row) => row.status === 'soon').length} /><Metric label="🟢 Upcoming" value={matches.filter((row) => row.status === 'upcoming').length} /></Columns>
        <Pills label="Filter by status" options={statusOptions} value={status} onChange={setStatus} />
        {high.length > 0 && <>
          <div><button type="button" title="High-confidence picks (model ≥75%)" onClick={() => setSlip(!slip)}>{slip ? '✕ Close Slip' : '🎫 Generate Bookie Slip'}</button></div>
          {slip && <div className="slip-card"><h3>🎾 HIGH CONFIDENCE PICKS</h3>
            {high.map((row, index) => <p key={index}><span className="slip-winner">✅ {favorite(row)}</span> <span className="slip-confidence">({pct(confidence(row), 0)})</span></p>)}</div>}
        </>}
      </> : <Metric label="WTA Matches Today" value={matches.length} />}
      {groups.map(([tournament, rows]) => <div className="match-list" key={tournament}>
        <h3 className="tournament-group-header">🏆 {tournament} · {rows[0].surfaceLabel}</h3>
        {rows.map((row, index) => <MatchCard row={row} key={row.match_id ?? row.fixture_id ?? index} atp={isATP} />)}
      </div>)}
      {isATP && <>
        <Caption><span className="status-dot status-live" />Live &nbsp; <span className="status-dot status-soon" />Starting soon &nbsp;
          <span className="status-dot" />Upcoming &nbsp; | &nbsp; ✅ High confidence ≥75% · 🟠 Medium 65–75% · <i>skip</i> &lt;65%</Caption>
        <Caption>API calls this month: {feeds.matchstat_calls} / 500 ({Math.max(0, 500 - feeds.matchstat_calls)} remaining)</Caption>
      </>}
    </>}
    <Footer />
  </>
}

export function Backlog() {
  const [filter, setFilter] = useState('All')
  const { data, error } = useSnapshot('backlog.json')
  const valid = useMemo(() => (data ?? []).filter((row) => row.model_prob_w != null)
    .sort((a, b) => b.tourney_date.localeCompare(a.tourney_date)), [data])
  const isCorrect = (row) => row.model_prob_w >= .5
  const isHigh = (row) => row.model_prob_w >= .75
  const highRows = valid.filter(isHigh)
  const accuracy = (rows) => rows.length ? rows.filter(isCorrect).length / rows.length : null
  const tiers = [[], [], []]
  for (const row of valid) {
    const p = row.model_prob_w
    if (p > 0 && p <= 1) tiers[p <= .65 ? 0 : p <= .75 ? 1 : 2].push(row)
  }
  const tierNames = tierLabels.filter((_, index) => tiers[index].length)
  const counts = tiers.filter((rows) => rows.length).map((rows) => rows.length)
  const accuracies = tiers.filter((rows) => rows.length).map(accuracy)
  const shown = valid.filter((row) => {
    if (filter === '✓ Correct') return isCorrect(row)
    if (filter === '✗ Wrong') return !isCorrect(row)
    if (filter === 'High Conf Only') return isHigh(row)
    return true
  }).slice(0, 50)
  return <>
    <h2>📋 Prediction Backlog</h2>
    <Caption>Recent model predictions vs actual match outcomes</Caption>
    {!data ? <Wait error={error} /> : <>
      <Columns><Metric label="Matches" value={count(data.length)} /><Metric label="Predicted" value={count(valid.length)} />
        <Metric label="Overall Accuracy" value={pct(accuracy(valid))} /><Metric label="High-Conf Accuracy" value={pct(accuracy(highRows))} /></Columns>
      {valid.length > 0 && <Columns>
        <div className="stack"><h4>Accuracy by Confidence Tier</h4><Chart label="Accuracy by Confidence Tier"
          traces={[{ type: 'bar', x: tierNames, y: accuracies, marker: { color: tierColors }, text: accuracies.map((value) => pct(value)), textposition: 'outside' }]}
          layout={{ yaxis: { range: [0, 1.05], tickformat: '.0%' }, height: 280 }} /></div>
        <div className="stack"><h4>Match Breakdown by Tier</h4><Chart label="Match Breakdown by Tier"
          traces={[{ type: 'bar', x: tierNames, y: counts, marker: { color: tierColors }, text: counts.map(String), textposition: 'outside' }]}
          layout={{ height: 280 }} /></div>
      </Columns>}
      <Pills label="Filter results" options={backlogOptions} value={filter} onChange={setFilter} />
      <div className="match-list">{shown.map((row, index) => <div className="match-card" key={index}>
        <span><strong>{row.winner_name}</strong> def. {row.loser_name} <small>{row.tourney_name} · {row.surface}</small></span>
        <span><span className={'prediction-' + tierColor(row.model_prob_w)}>{pct(row.model_prob_w, 0)}</span>
          {' '}<strong className={isCorrect(row) ? 'prediction-high' : 'live-label'} aria-label={isCorrect(row) ? 'Correct' : 'Wrong'}>{isCorrect(row) ? '✓' : '✗'}</strong></span>
      </div>)}</div>
    </>}
    <Footer />
  </>
}

