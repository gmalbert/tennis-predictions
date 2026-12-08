import assert from 'node:assert/strict'
import { readFile, access } from 'node:fs/promises'
import test from 'node:test'
import { drawRandom, projectedPath, simulateDraw } from './draw.js'
import { featureVector, loadModel, predict } from './inference.js'
import { matchDistribution, stateProbability } from './scoring.js'

const near = (actual, expected, tolerance = 1e-10) =>
  assert.ok(Math.abs(actual - expected) <= tolerance, actual + ' differs from ' + expected)

test('exact scoring and live state agree with the original Python engine', () => {
  const dist = matchDistribution(.63, .61, 3)
  near(dist.matchWin, .6003878347828672)
  near(dist.straight, .5090672599498496)
  near(dist.games, 25.133116903400904)
  near(stateProbability(dist.setWin, dist.needed, 1, 0), .8127986058035251)
  assert.equal(stateProbability(dist.setWin, dist.needed, 2, 1), 1)
  const symmetric = matchDistribution(.7, .7, 5)
  near(symmetric.matchWin, .5)
  near([...symmetric.matchScores.values()].reduce((a, b) => a + b), 1)
})

test('draw uses the original seeded Monte Carlo stream', () => {
  const random = drawRandom()
  assert.equal(random(), .7739560485559633)
  assert.equal(random(), .4388784397520523)
  const players = ['A', 'B', 'C', 'D']
  const probability = () => .6
  const result = simulateDraw(players, probability, 250)
  assert.deepEqual(result.map((row) => row.champion), [.368, .248, .228, .156])
  assert.deepEqual(result.map((row) => row.finalist), [.584, .416, .600, .400])
  assert.deepEqual(projectedPath(players, 'A', probability).map((row) => row.opponent), ['B', 'C'])
})

const reference = new URL('../.parity.json', import.meta.url)
const available = await access(reference).then(() => true, () => false)

test('the model refuses to predict players outside its index', async () => {
  const read = async (file) => JSON.parse(await readFile(new URL('../public/snapshot/' + file, import.meta.url), 'utf8'))
  const [model, { players }, matchups] = await Promise.all([loadModel(read), read('rankings.json'), read('matchups.json')])
  // Two unknown players carry zero information: every such match would show
  // the same constant probability, so predict must return null instead.
  assert.equal(predict(model, players, matchups, 'Unknown Player A', 'Unknown Player B', 'Hard'), null)
  assert.equal(predict(model, players, matchups, 'Unknown Player A', 'Unknown Player B', 'Clay', .6), null)
  // A single known player still yields a real number.
  const known = Object.keys(players).at(-1)
  assert.equal(typeof predict(model, players, matchups, known, 'Unknown Player B', 'Hard'), 'number')
})

test('exported model and feature vectors match Python across players, surfaces and market inputs',
  { skip: !available && 'Generate parity fixtures with export_web_snapshot --verify-model web/.parity.json' }, async () => {
    const read = async (file) => JSON.parse(await readFile(new URL('../public/snapshot/' + file, import.meta.url), 'utf8'))
    const cases = JSON.parse(await readFile(reference, 'utf8'))
    const [model, { players }, matchups] = await Promise.all([loadModel(read), read('rankings.json'), read('matchups.json')])
    assert.ok(cases.length, 'parity fixtures must contain reference probabilities')
    for (const item of cases) {
      const { first, second, surface, market } = item
      const vector = featureVector(model.features, players, matchups, first, second, surface, market)
      assert.equal(vector.length, item.features.length)
      vector.forEach((actual, index) => {
        assert.ok(Math.abs(actual - item.features[index]) < 1e-9,
          [first, second, surface, model.features[index], actual, item.features[index]].join(' / '))
      })
      near(predict(model, players, matchups, first, second, surface, market), item.probability, 2e-6)
    }
  })

