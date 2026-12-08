import { useMemo, useState } from 'react'
import { Alert, Chart, Columns, Expander, Footer, Metric, Select, SurfaceColors, Table, Tabs, Wait, count, fix, pct, useSnapshot } from './ui.jsx'

const surfaces = ['Hard', 'Clay', 'Grass']
const profileSections = ['Ranking History', 'Surface Splits', 'Recent Results', 'Tournament History']
const meetingFields = ['tourney_date', 'tourney_name', 'surface', 'round', 'winner_name', 'loser_name', 'score']

export function usePlayerProfile(name, rankings) {
  const shard = name && rankings?.players[name]?.profile
  const result = useSnapshot(shard != null && shard !== '' ? 'profiles/' + shard + '.json' : null)
  return { data: result.data?.[name], error: result.error }
}

function PredictionOutput({ first, second, prob, surface, comparison, rankings }) {
  if (prob == null) return <Alert kind="warning">No model data for this matchup — at least one player is
    outside the model's training universe (main tour since 2020). Try the ELO Rankings tab instead.</Alert>
  const confidence = Math.max(prob, 1 - prob)
  const firstWins = prob >= .5
  const winner = firstWins ? first : second
  const tier = confidence >= .75 ? 'HIGH' : confidence >= .65 ? 'MEDIUM' : 'LOW'
  const color = { HIGH: '#11998e', MEDIUM: '#f7971e', LOW: '#eb3349' }[tier]
  const probabilities = [prob, 1 - prob]
  return <>
    <div><div className="confidence-meter" role="meter" aria-label="Prediction confidence" aria-valuemin={0} aria-valuemax={100} aria-valuenow={100 * confidence}>
      <div className="confidence-fill" style={{ width: pct(confidence), backgroundColor: color }} /></div>
      <p className="confidence-label"><strong>Confidence: {pct(confidence)}</strong> ({tier})</p></div>
    <div className="winner-highlight">
      <h3>🏆 Predicted Winner: {winner}</h3>
      <p>{pct(confidence)} probability{surface && ' · ' + surface}</p>
    </div>
    {comparison && <Columns>{[first, second].map((name, index) => <div className="stack" key={name}>
      <h4>{name}</h4>
      {rankings?.players[name]?.elo != null && <Metric label="ELO" value={fix(rankings.players[name].elo)} />}
      <Metric label="Win Probability" value={pct(probabilities[index])} />
    </div>)}</Columns>}
    <Chart label="Win Probability" traces={[first, second].map((name, index) => ({
      type: 'bar', y: ['Win Probability'], x: [probabilities[index]], name, orientation: 'h',
      marker: { color: (index === 0) === firstWins ? color : '#9ca3af' },
      text: [pct(probabilities[index])], textposition: 'inside', textfont: { color: 'white' },
    }))} layout={{ barmode: 'stack', xaxis: { range: [0, 1], visible: false }, height: 80,
      margin: { l: 100, r: 10, t: 5, b: 28 }, legend: { orientation: 'h', y: -.2, x: 0 } }} />
  </>
}

export function MatchPrediction({ index, rankings, prediction, modelError }) {
  const [first, setFirst] = useState(index.players[0])
  const [second, setSecond] = useState(index.players[1])
  const [surface, setSurface] = useState('Hard')
  return <>
    <h2>🔮 Match Prediction</h2>
    {!index.model_available ? <Alert kind="warning">No trained model found. Run <code>python train.py</code> to train the model.</Alert> : <>
      <Columns sizes={[5, 2, 5]}><Select label="Player 1" options={index.players} value={first} onChange={setFirst} />
        <Select label="Surface" options={surfaces} value={surface} onChange={setSurface} />
        <Select label="Player 2" options={index.players} value={second} onChange={setSecond} /></Columns>
      {first === second ? <Alert kind="warning">Select two different players.</Alert> : !prediction ? <Wait error={modelError} />
        : <PredictionOutput first={first} second={second} prob={prediction(first, second, surface)} comparison rankings={rankings} />}
    </>}
    <Footer />
  </>
}

export function PlayerAnalysis({ index, rankings, rankingsError, prediction }) {
  const [name, setName] = useState(index.players[0])
  const [opponentChoice, setOpponent] = useState(index.players[1])
  const [sub, setSub] = useState(0)
  const [surface, setSurface] = useState('All')
  const options = useMemo(() => index.players.filter((item) => item !== name), [index.players, name])
  const opponent = options.includes(opponentChoice) ? opponentChoice : options[0]
  const { data: profile, error } = usePlayerProfile(name, rankings)
  const { data: history, error: historyError } = useSnapshot('history.json')
  const meetings = useMemo(() => (history ?? []).filter((row) =>
    (surface === 'All' || row.surface?.toLowerCase() === surface.toLowerCase())
    && ((row.winner_name === name && row.loser_name === opponent) || (row.winner_name === opponent && row.loser_name === name)))
    .sort((a, b) => b.tourney_date.localeCompare(a.tourney_date)), [history, name, opponent, surface])
  const wins = meetings.filter((row) => row.winner_name === name).length
  const rating = profile?.ranking_history
  const surfaceElo = surfaces.filter((key) => profile?.surface_elos?.[key] != null)
  const surfaceValues = surfaceElo.map((key) => profile.surface_elos[key])
  return <>
    <h2>👤 Player Analysis</h2>
    <Select label="Select a player" options={index.players} value={name} onChange={setName} />
    {!profile ? <Wait error={error ?? rankingsError} /> : <>
      <Columns><Metric label="Overall ELO" value={fix(profile.overall_elo)} />
        <Metric label="Recent Form (last 15)" value={profile.last15_wins + '/' + profile.last15_matches} delta={pct(profile.last15_wins / profile.last15_matches, 0)} />
        <Metric label="Total Matches (since 2020)" value={count(profile.matches)} /></Columns>
      {profile.specialist_badge && <Alert kind="success">Surface specialist: {profile.specialist_badge}</Alert>}
      <Tabs nested labels={profileSections} selected={sub} onChange={setSub} />
      <div role="tabpanel" aria-label={profileSections[sub]}>
        {sub === 0 && rating?.length > 0 && <Chart label="Ranking and Elo trajectory" traces={['ranking', 'elo', 'surface_elo'].map((metric) => ({
          type: 'scatter', mode: 'lines', name: metric, x: rating.map((row) => row.date), y: rating.map((row) => row[metric]),
        }))} layout={{ title: { text: 'Ranking and Elo trajectory' }, height: 450, xaxis: { title: { text: 'date' } }, yaxis: { title: { text: 'value' } } }} />}
        {sub === 1 && <Table name="Surface Splits" rows={profile.surface_splits} />}
        {sub === 2 && <Table name="Recent Results" rows={profile.recent_results} columns={meetingFields} />}
        {sub === 3 && <Table name="Tournament History" rows={profile.tournament_history} />}
      </div>
      {surfaceElo.length > 0 && <><h4>ELO by Surface</h4><Chart label="ELO by Surface" traces={[{
        type: 'bar', x: surfaceElo, y: surfaceValues, marker: { color: surfaceElo.map((s) => SurfaceColors[s]) },
        width: .4, text: surfaceValues.map((value) => fix(value)), textposition: 'outside',
      }]} layout={{ height: 260, yaxis: { range: [Math.min(...surfaceValues) - 80, Math.max(...surfaceValues) + 60] } }} /></>}
      <hr />
      <h4>Head-to-Head Prediction</h4>
      <Columns sizes={[4, 2]}><Select label="Opponent" options={options} value={opponent} onChange={setOpponent} />
        <Select label="Surface" options={['All', ...surfaces]} value={surface} onChange={setSurface} /></Columns>
      {!history ? <Wait error={historyError} /> : <>
        <Columns><Metric label={name + ' H2H wins'} value={wins} /><Metric label={opponent + ' H2H wins'} value={meetings.length - wins} />
          <Metric label="Meetings" value={meetings.length} delta={surface} /></Columns>
        <Expander label="Historical H2H meetings"><Table name="Historical H2H meetings" rows={meetings} columns={meetingFields} /></Expander>
      </>}
      {prediction && opponent && <PredictionOutput first={name} second={opponent} surface={surface}
        prob={prediction(name, opponent, surface === 'All' ? 'Hard' : surface)} />}
      {!index.model_available && <Alert>Train a model first (<code>python train.py</code>) to see H2H predictions.</Alert>}
    </>}
    <Footer />
  </>
}

