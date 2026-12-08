import { useEffect, useMemo, useState } from 'react'
import { Alert, Caption, Chart, Columns, Expander, Metric, MultiSelect, NumberControl, Pills, Range, Select, SurfaceBadges,
  Table, Tabs, Wait, fix, pct, snapshot, useSnapshot } from './ui.jsx'
import { describeSurface, groupTournaments, marketProbability } from './schedule.jsx'
import { matchDistribution, participation, stateProbability } from './scoring.js'
import { projectedPath, simulateDraw, validDraw } from './draw.js'
import { usePlayerProfile } from './players.jsx'

const drawSurfaces = ['Hard', 'Clay', 'Grass', 'Indoor Hard']
const simulationOptions = [250, 500, 1000, 2500, 5000, 10000]
const hubOrders = ['First to start', 'Last to start', 'Most matches', 'A–Z']

const hubWhen = (value) => value
  ? new Intl.DateTimeFormat('en-US', { weekday: 'short', month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' })
    .format(new Date(value)) : '—'

const hubRange = ({ start, end }) => {
  if (start == null) return null
  const day = new Intl.DateTimeFormat('en-US', { month: 'short', day: 'numeric' })
  if (new Date(start).toDateString() === new Date(end).toDateString()) return day.format(new Date(start))
  const month = new Intl.DateTimeFormat('en-US', { month: 'short' })
  return month.format(new Date(start)) === month.format(new Date(end))
    ? day.format(new Date(start)) + '–' + new Intl.DateTimeFormat('en-US', { day: 'numeric' }).format(new Date(end))
    : day.format(new Date(start)) + '–' + day.format(new Date(end))
}

const hubStamps = (rows) => rows.map((row) => row.date ? new Date(row.date).getTime() : NaN)
  .filter((value) => !Number.isNaN(value))
const formatPercentNumber = (number) => number.toFixed(1) + '%'
const scoreFormat = (number) => number.toFixed(3)
const drawPercentages = ['quarterfinal', 'semifinal', 'finalist', 'champion']
const valueFields = ['tournament', 'surface', 'bookmaker', 'selection', 'opponent', 'decimal_odds', 'model_probability',
  'market_probability', 'edge', 'surface_delta', 'expected_value', 'surface_arbitrage', 'coverage']

function hubSurface(value) {
  return String(value ?? '').toLowerCase().includes('indoor') ? 'Indoor Hard' : describeSurface(value) === '—' ? 'Hard' : describeSurface(value)
}

export function TournamentHub({ index, feeds, prediction, modelError }) {
  const candidates = index.draw_players
  const [entrants, setEntrants] = useState(candidates.slice(0, 8))
  const [surface, setSurface] = useState('Hard')
  const [simulations, setSimulations] = useState(1000)
  const [focus, setFocus] = useState(candidates[0])
  const [result, setResult] = useState(null)
  const [target, setTarget] = useState('')
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(false)
  const [hubOrder, setHubOrder] = useState(hubOrders[0])
  const tournamentGroups = useMemo(() => {
    const byName = (a, b) => a.name.localeCompare(b.name)
    const shaped = groupTournaments(feeds?.hub ?? []).map(([name, fixtures]) => {
      const stamps = hubStamps(fixtures)
      const rows = [...fixtures].sort((a, b) => (a.date ? new Date(a.date).getTime() : Infinity)
        - (b.date ? new Date(b.date).getTime() : Infinity))
      return { name, fixtures: rows, start: stamps.length ? Math.min(...stamps) : null,
        end: stamps.length ? Math.max(...stamps) : null, count: fixtures.length }
    })
    if (hubOrder === 'A–Z') return shaped.sort(byName)
    if (hubOrder === 'Most matches') return shaped.sort((a, b) => b.count - a.count || byName(a, b))
    if (hubOrder === 'Last to start') return shaped.sort((a, b) => (b.start ?? -Infinity) - (a.start ?? -Infinity) || byName(a, b))
    return shaped.sort((a, b) => (a.start ?? Infinity) - (b.start ?? Infinity) || byName(a, b))
  }, [feeds?.hub, hubOrder])
  const valid = validDraw(entrants)
  const energy = index.fatigue[focus]
  const speed = index.speed[surface === 'Indoor Hard' ? 'Hard' : surface]
  const winProb = (a, b, court) => prediction ? prediction(a, b, court) ?? .5 : .5
  function run() {
    setBusy(true)
    setError(false)
    setTimeout(() => {
      try {
        const rows = simulateDraw(entrants, (a, b) => winProb(a, b, surface), simulations)
        setResult({ rows, entrants: [...entrants], surface })
        setTarget(rows[0].player)
      } catch {
        setError(true)
      } finally {
        setBusy(false)
      }
    }, 20)
  }
  return <>
    <h2>Tournament Hub &amp; Grand Slam Mode</h2>
    <Caption>Draws, surface context, projected paths, fatigue, and Monte Carlo outrights.</Caption>
    {tournamentGroups.length ? <>
      <Pills label="Sort tournaments" options={hubOrders} value={hubOrder} onChange={setHubOrder} />
      {tournamentGroups.map((group) => {
        const court = hubSurface(group.fixtures[0].surface)
        const badge = SurfaceBadges[court] ?? court
        const range = hubRange(group)
        const label = `${group.name} · ${badge}${range ? ' · ' + range : ''} · ${group.count} ${group.count === 1 ? 'match' : 'matches'}`
        return <Expander key={group.name} label={label}>
          <Table name={group.name} rows={group.fixtures.map((row) => {
            const rank1 = row.rank_p1 ?? row.player1_ranking
            const rank2 = row.rank_p2 ?? row.player2_ranking
            const p1 = row.player1_name ?? 'TBD'
            const p2 = row.player2_name ?? 'TBD'
            const model = prediction?.(p1, p2, court)
            return { When: hubWhen(row.date), Round: row.round || '—', 'P1 seed/rank': rank1 ?? '—', 'Player 1': p1,
              'P2 seed/rank': rank2 ?? '—', 'Player 2': p2, Surface: badge, 'P1 model': model == null ? '—' : model,
              Flag: rank1 && rank2 && model != null && (rank1 < rank2) !== (model >= .5) ? '⚠️ model/seed mismatch' : '',
              Tracker: row.status || 'Scheduled' }
          })} />
        </Expander>
      })}
    </> : <Alert>No live weekly draw feed is cached. The historical draw simulator remains available below.</Alert>}
    <MultiSelect label="Draw entrants (power-of-two selection)" options={candidates} value={entrants} onChange={setEntrants} limit={128} />
    <Select label="Draw surface" options={drawSurfaces} value={surface} onChange={setSurface} />
    <Range label="Monte Carlo simulations" min={0} max={simulationOptions.length - 1}
      value={simulationOptions.indexOf(simulations)} onChange={(i) => setSimulations(simulationOptions[i])}
      format={(i) => simulationOptions[i].toString()} hideEnds />
    {valid ? <div><button className="primary" type="button" onClick={run}
      disabled={busy || (index.model_available && !prediction && !modelError)}>{busy ? 'Simulating…' : 'Simulate draw'}</button></div>
      : <Alert kind="warning">Select 2, 4, 8, 16, 32, 64, or 128 unique entrants to simulate the draw.</Alert>}
    {error && <Alert kind="error">The draw could not be simulated.</Alert>}
    {result && <>
      <Table name="Draw simulation" rows={result.rows} progress={drawPercentages} height={605}
        formats={Object.fromEntries(drawPercentages.map((key) => [key, pct]))}
        labels={Object.fromEntries(drawPercentages.map((key) => [key, key[0].toUpperCase() + key.slice(1)]))} />
      <Select label="Projected path" options={result.rows.map((row) => row.player)} value={target} onChange={setTarget} />
      <Table rows={projectedPath(result.entrants, target, (a, b) => winProb(a, b, result.surface))} name="Projected path" />
    </>}
    <Columns>
      <div className="stack"><Select label="Fatigue player" options={candidates} value={focus} onChange={setFocus} />
        <Metric label="Projected energy" value={fix(energy?.energy) + '%'} help={(energy?.matches_14d ?? 0) + ' matches in 14 days'} /></div>
      <Metric label="Surface speed" value={fix(speed?.speed_score) + '/100'} delta={speed?.label} />
      <Metric label="Champion profile metrics" value={index.champions.length} delta="historical finals" />
    </Columns>
    <Expander label="Historical champion profile"><Table name="Historical champion profile" rows={index.champions} /></Expander>
  </>
}

function ReadyBetting({ index, feeds, prediction, rankings }) {
  const [minEdge, setMinEdge] = useState(3)
  const [p1, setP1] = useState(index.players[0])
  const [p2, setP2] = useState(index.players[1])
  const [bestOf, setBestOf] = useState(3)
  const [serve1, setServe1] = useState(.63)
  const [serve2, setServe2] = useState(.61)
  const [risk1, setRisk1] = useState(1)
  const [risk2, setRisk2] = useState(1)
  const [sets1, setSets1] = useState(0)
  const [sets2, setSets2] = useState(0)
  const { data: prices, error: pricesError } = useSnapshot('prices.json')
  const [values, setValues] = useState([])
  const live = useMemo(() => [...(feeds?.atp ?? []), ...(feeds?.wta ?? [])].filter((row) => row.player1_name && row.player2_name), [feeds?.atp, feeds?.wta])
  const draftKings = live.filter((row) => /draftkings/i.test(row.bookmaker ?? row.sportsbook ?? ''))
  const baseline = draftKings.length ? draftKings : live
  const threshold = minEdge / 100
  useEffect(() => {
      let subscribed = true
      const eligible = baseline.flatMap((row) => {
        const a = Number(row.odds_p1)
        const b = Number(row.odds_p2)
        const m = marketProbability(a, b)
        if (m == null || !prediction) return []
        const surface = hubSurface(row.surface)
        const p = prediction(row.player1_name, row.player2_name, surface, m)
        // Players outside the model index yield no probability, hence no
        // fabricated edge — skip instead of inventing value bets.
        if (p == null) return []
        return [
          [row.player1_name, row.player2_name, p, m, a],
          [row.player2_name, row.player1_name, 1 - p, 1 - m, b],
        ].filter(([, , prob, market]) => prob - market >= threshold).map(([selection, opponent, prob, market, odds]) => ({
          tournament: row.tournament, surface, bookmaker: row.bookmaker ?? row.sportsbook ?? 'Best available',
          selection, opponent, decimal_odds: odds, model_probability: prob, market_probability: market,
          edge: prob - market, expected_value: prob * odds - 1, coverage: 'Model + price',
        }))
      })
      Promise.all(eligible.map(async (item) => {
        const profileKey = rankings?.players[item.selection]?.profile
        const profile = profileKey == null ? {} : (await snapshot('profiles/' + profileKey + '.json'))[item.selection]
        const overall = profile?.win_rate ?? .5
        const surfaceRate = profile?.surface_splits?.find((row) => row.surface.toLowerCase() === item.surface.toLowerCase())?.win_rate ?? overall
        return { ...item, surface_delta: surfaceRate - overall, surface_arbitrage: surfaceRate - overall >= .08 }
      })).then((rows) => { if (subscribed) setValues(rows.sort((a, b) => b.edge - a.edge || b.expected_value - a.expected_value)) })
        .catch(() => { if (subscribed) setValues(eligible) })
      return () => { subscribed = false }
  }, [live, rankings, prediction, threshold])
  const dist = useMemo(() => matchDistribution(serve1, serve2, bestOf), [serve1, serve2, bestOf])
  const scenario = participation(dist.matchWin, risk1 / 100, risk2 / 100)
  const { bets } = index
  return <>
    <h2>Betting &amp; Match-State Lab</h2>
    <Caption>Paper-only value, surface arbitrage, set markets, price history, CLV, and release gates.</Caption>
    <Range label="Minimum de-vigged edge (%)" min={0} max={15} step={.5} value={minEdge} onChange={setMinEdge} format={formatPercentNumber} />
    {!live.length ? <Alert>No live priced matches are cached; the scoring simulator and CLV tracker remain available.</Alert> : <>
      <Caption>{draftKings.length ? 'DraftKings moneyline selected as the value baseline.' : 'DraftKings is not present in the current cache; using the best available two-way moneyline.'}</Caption>
      {values.length ? <Table name="Value selections" rows={values} columns={valueFields} /> : <Alert>No current selections clear the edge threshold.</Alert>}
    </>}
    <h3>Exact scoring &amp; set handicap analysis</h3>
    <Columns>
      <Select label="Player 1" options={index.players} value={p1} onChange={setP1} />
      <Select label="Player 2" options={index.players} value={p2} onChange={setP2} />
      <Select label="Format" options={[3, 5]} value={bestOf} onChange={(value) => {
        setBestOf(value)
        const limit = Math.floor(value / 2) + 1
        setSets1(Math.min(sets1, limit))
        setSets2(Math.min(sets2, limit))
      }} format={(value) => 'Best of ' + value} />
    </Columns>
    <Range label="P1 serve-point probability" min={.45} max={.8} step={.005} value={serve1} onChange={setServe1} format={scoreFormat} />
    <Range label="P2 serve-point probability" min={.45} max={.8} step={.005} value={serve2} onChange={setServe2} format={scoreFormat} />
    <Columns>
      <Metric label={p1 + ' match'} value={pct(dist.matchWin)} />
      <Metric label="Straight sets" value={pct(dist.straight)} />
      <Metric label={p1 + ' −1.5 sets'} value={pct(dist.p1Straight)} />
      <Metric label="Expected games" value={fix(dist.games, 1)} />
    </Columns>
    <Expander label="Participation and retirement scenarios">
      <Range label="P1 retirement / non-completion risk (%)" min={0} max={25} step={.5} value={risk1} onChange={setRisk1} format={formatPercentNumber} />
      <Range label="P2 retirement / non-completion risk (%)" min={0} max={25} step={.5} value={risk2} onChange={setRisk2} format={formatPercentNumber} />
      <Columns><Metric label="P1 conditional on completion" value={pct(dist.matchWin)} />
        <Metric label="P1 unconditional" value={pct(scenario.unconditional)} /><Metric label="Match completion" value={pct(scenario.complete)} /></Columns>
    </Expander>
    <Chart label="Exact match-score distribution" traces={[{ type: 'bar', x: Array.from(dist.matchScores.keys()), y: Array.from(dist.matchScores.values()) }]}
      layout={{ title: { text: 'Exact match-score distribution' }, margin: { l: 65, r: 15, t: 45, b: 54 }, xaxis: { title: { text: 'Match score' } }, yaxis: { title: { text: 'Probability' } }, height: 450 }} />
    <Expander label="Exact scoring explanation & live state">
      <p>Serve-point probabilities are converted to hold probabilities, then propagated through alternating service games, tiebreaks, and a best-of-{bestOf} match state machine.</p>
      <NumberControl label="P1 sets won" max={dist.needed} value={sets1} onChange={setSets1} />
      <NumberControl label="P2 sets won" max={dist.needed} value={sets2} onChange={setSets2} />
      <Metric label="Live state P1 win" value={pct(stateProbability(dist.setWin, dist.needed, sets1, sets2))} />
      <Table name="Set score probabilities" rows={[...dist.setScores].sort((a, b) => b[1] - a[1]).map(([score, chance]) => ({ 'Set score': score, Probability: chance }))} />
    </Expander>
    <h3>Bet tracker &amp; CLV</h3>
    <Columns><Metric label="Paper bets" value={bets.bets} /><Metric label="Settled" value={bets.settled} />
      <Metric label="ROI" value={pct(bets.roi)} /><Metric label="Mean CLV" value={pct(bets.mean_clv)} /></Columns>
    {pricesError && <Wait error={pricesError} />}
    {prices?.bets.length > 0 && <Table name="Paper bets" rows={prices.bets} />}
    {prices?.price_history.length > 0 && <Expander label="Observed price history"><Table name="Observed price history" rows={prices.price_history} /></Expander>}
    <Alert kind="warning">Strategy mode: <strong>{index.release.mode.replaceAll('_', ' ').replace(/\b\w/g, (letter) => letter.toUpperCase())}</strong></Alert>
    <details className="json-view" open><summary title="Strategy checks">&#123; &#125;</summary><pre>{JSON.stringify(index.release.checks, null, 2)}</pre></details>
  </>
}

export function BettingLab(props) { return <ReadyBetting {...props} /> }

export function Intelligence({ index, rankings }) {
  const { data, error } = useSnapshot('intelligence.json')
  const [sub, setSub] = useState(0)
  const [stars, setStars] = useState(false)
  const [switches, setSwitches] = useState(false)
  const [veterans, setVeterans] = useState(false)
  const [segment, setSegment] = useState('')
  const [name, setName] = useState(index.rating_players[0])
  const [chosen, setChosen] = useState(index.rating_players[1])
  const options = index.rating_players.filter((item) => item !== name)
  const comparison = options.includes(chosen) ? chosen : options[0]
  const primary = usePlayerProfile(sub === 1 ? name : null, rankings)
  const other = usePlayerProfile(sub === 1 ? comparison : null, rankings)
  const history = useSnapshot(sub === 1 ? 'history.json' : null)
  if (!data) return <><h2>Rankings, Tour Analytics &amp; Player Intelligence</h2><Wait error={error} /></>
  const segments = [...new Set(data.segments.map((row) => row.segment))].sort()
  const activeSegment = segments.includes(segment) ? segment : segments[0]
  const meetings = (history.data ?? []).filter((row) =>
    row.winner_name === name && row.loser_name === comparison || row.winner_name === comparison && row.loser_name === name)
  const wins = meetings.filter((row) => row.winner_name === name).length
  return <>
    <h2>Rankings, Tour Analytics &amp; Player Intelligence</h2>
    <h3>Rankings vs model Elo</h3><Table name="Rankings vs model Elo" rows={data.ratings} />
    <Expander label="Race to Finals projection"><Table name="Race to Finals projection" rows={data.race} /></Expander>
    <div><button type="button" onClick={() => setStars(true)}>Find 52-week rising stars</button></div>
    {stars && <Table name="52-week rising stars" rows={data.stars} />}
    <Tabs nested labels={['Tour accuracy', 'Slam form book', 'Surface switches & upsets', 'Veteran trajectories']} selected={sub} onChange={setSub} />
    {sub === 0 && <div className="stack" role="tabpanel" aria-label="Tour accuracy">{segments.length ? <>
      <Select label="Report dimension" options={segments} value={activeSegment} onChange={setSegment} />
      <Table name="Segmented calibration metrics" rows={data.segments.filter((row) => row.segment === activeSegment)} />
    </> : <Alert>Retrain the enhanced model to populate segmented calibration metrics.</Alert>}
      <Caption>Coverage badge: ATP historical · market comparison when closing prices exist · WTA live schedule partial</Caption></div>}
    {sub === 1 && <div className="stack" role="tabpanel" aria-label="Slam form book">
      <Select label="Grand Slam player" options={index.rating_players} value={name} onChange={setName} />
      {!primary.data ? <Wait error={primary.error} /> : <>
        <Columns><Metric label="Momentum" value={fix(primary.data.momentum) + '/100'} /><Metric label="Career sample" value={primary.data.matches} />
          <Metric label="Surface badge" value={primary.data.specialist_badge || 'All-court'} /></Columns>
        <Table name="Slam form book" rows={primary.data.slam} />
      </>}
      <h4>Player statistics comparison</h4>
      <Select label="Compare with" options={options} value={comparison} onChange={setChosen} />
      <Columns>{[[name, primary], [comparison, other]].map(([player, profile]) => <div className="stack" key={player}>
        <strong>{player}</strong>
        {!profile.data ? <Wait error={profile.error} /> : <>
          <Metric label="Win rate" value={pct(profile.data.win_rate)} /><Metric label="Momentum" value={fix(profile.data.momentum) + '/100'} />
          <Table name={player + ' surface splits'} rows={profile.data.surface_splits} />
        </>}</div>)}</Columns>
      {primary.data && other.data && <Table name="Player statistics comparison"
        rows={Object.keys(primary.data.comparison).map((key) => ({ Statistic: key, [name]: primary.data.comparison[key], [comparison]: other.data.comparison[key] }))} />}
      {history.data && <Caption>Direct H2H: {name} {wins}–{meetings.length - wins} {comparison} across {meetings.length} meetings.</Caption>}
    </div>}
    {sub === 2 && <div className="stack" role="tabpanel" aria-label="Surface switches & upsets"><h4>Shock results</h4>
      <Table name="Shock results" rows={data.upsets} />
      <div><button type="button" onClick={() => setSwitches(true)}>Compute surface-switch targets</button></div>
      {switches && <Table name="Surface-switch targets" rows={data.switches} />}</div>}
    {sub === 3 && <div className="stack" role="tabpanel" aria-label="Veteran trajectories"><div>
      <button type="button" onClick={() => setVeterans(true)}>Compute veteran trajectories</button></div>
      {veterans ? <Table name="Veteran trajectories" rows={data.veterans} />
        : <Caption>Run the analysis to project decline, remaining competitive years, and 12-month retirement risk for players 35+.</Caption>}</div>}
  </>
}

