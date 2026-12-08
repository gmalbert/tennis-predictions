import { useEffect, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { loadModel, predict } from './inference.js'
import { localDay } from './dates.js'
import { Alert, Caption, Tabs, Wait, snapshot, snapshotURL, useSnapshot } from './ui.jsx'
import { BettingLab, Intelligence, TournamentHub } from './roadmap.jsx'
import { Schedule, Backlog } from './schedule.jsx'
import { MatchPrediction, PlayerAnalysis } from './players.jsx'
import { EloRankings, MatchExplorer, ModelStats } from './reports.jsx'
import './style.css'

const tabs = [
  ['hub', '🏆 Tournament Hub', TournamentHub], ['betting', '💹 Betting Lab', BettingLab],
  ['intelligence', '🧠 Intelligence', Intelligence], ['atp', "📡 Today's ATP", Schedule],
  ['wta', "🎾 Today's WTA", Schedule], ['backlog', '📋 Prediction Backlog', Backlog],
  ['prediction', '🔮 Match Prediction', MatchPrediction], ['players', '👤 Player Analysis', PlayerAnalysis],
  ['elo', '📊 ELO Rankings', EloRankings], ['explorer', '📂 Match Explorer', MatchExplorer],
  ['model', '📈 Model Stats', ModelStats],
]
const modelTabs = new Set(['hub', 'betting', 'atp', 'prediction', 'players', 'explorer'])
const readTab = () => Math.max(0, tabs.findIndex(([key]) => key === window.location.hash.slice(1)))

function App() {
  const { data: index, error } = useSnapshot('index.json')
  const feeds = useSnapshot('feeds.json')
  const [active, selectTab] = useState(readTab)
  const [visited, setVisited] = useState(() => new Set([readTab()]))
  const [prediction, setPrediction] = useState({})
  const requestedModel = [...visited].some((id) => modelTabs.has(tabs[id][0]))
  const requestedRankings = requestedModel || visited.has(8) || visited.has(2)
  const [rankings, setRankings] = useState()

  function changeTab(id, updateURL = true) {
    selectTab(id)
    setVisited((previous) => new Set([...previous, id]))
    if (updateURL) history.replaceState(null, '', '#' + tabs[id][0])
  }

  useEffect(() => {
    const listener = () => changeTab(readTab(), false)
    window.addEventListener('hashchange', listener)
    return () => window.removeEventListener('hashchange', listener)
  }, [])

  useEffect(() => {
    if (!requestedRankings) return
    let subscribed = true
    snapshot('rankings.json').then(
      (result) => { if (subscribed) setRankings({ data: result }) },
      (error) => { if (subscribed) setRankings({ error }) },
    )
    return () => { subscribed = false }
  }, [requestedRankings])

  useEffect(() => {
    if (!requestedModel || !index?.model_available) return
    let subscribed = true
    Promise.all([loadModel(snapshot), snapshot('rankings.json'), snapshot('matchups.json')]).then(
      ([model, data, matchups]) => {
        if (!subscribed) return
        setPrediction({ run: (first, second, surface, market) => predict(model, data.players, matchups, first, second, surface, market) })
      },
      (error) => { if (subscribed) setPrediction({ error }) },
    )
    return () => { subscribed = false }
  }, [index?.model_available, requestedModel])

  const [key] = tabs[active]
  // "Today" is the visitor's local day: fixture rows carry timezone-aware start
  // times, so each browser keeps only the matches that fall on its own today.
  const today = localDay()
  const current = feeds.data?.date === today
  const dayOf = (row) => row.date ? localDay(row.date) : null
  const todayRows = (rows) => (rows ?? []).filter((row) => {
    const day = dayOf(row)
    return day === null ? current : day === today
  })
  const currentFeeds = feeds.data ? {
    ...feeds.data, atp: todayRows(feeds.data.atp), wta: todayRows(feeds.data.wta),
    live_atp: current ? feeds.data.live_atp : [], live_wta: current ? feeds.data.live_wta : [],
    hub: (feeds.data.hub ?? []).filter((row) => { const day = dayOf(row); return day === null || day >= today }),
  } : undefined
  return <main className="dashboard">
    <header>
      <img className="brand" src={snapshotURL('logo.png')} width="180" alt="Tennis Predictions logo" />
      <h1>Tennis Predictions</h1>
      {index && <Caption>Data current to: {currentFeeds?.online ? currentFeeds.date : index.history_end}</Caption>}
    </header>
    <Tabs labels={tabs.map(([, label]) => label)} selected={active} onChange={changeTab} />
    {!index ? <div className="panel"><Wait error={error} /></div> : tabs.map(([id, label, Content], position) =>
      visited.has(position) && <section className="panel" role="tabpanel" id={'panel-' + id} aria-label={label}
        key={id} hidden={key !== id}>
        {active === position && modelTabs.has(id) && prediction.error && <Alert kind="warning">The model snapshot couldn’t be loaded.</Alert>}
        <Content index={index} feeds={currentFeeds} feedError={feeds.error} rankings={rankings?.data}
          rankingsError={rankings?.error} prediction={prediction.run} modelError={prediction.error} circuit={id} />
      </section>)}
  </main>
}

createRoot(document.getElementById('root')).render(<App />)

