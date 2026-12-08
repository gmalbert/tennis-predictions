const sigmoid = (value) => 1 / (1 + Math.exp(-value))

async function loadEstimator(spec, read) {
  if (spec.tree_files) spec.trees = (await Promise.all(spec.tree_files.map(read))).flat()
  if (spec.kind === 'calibrated') await loadEstimator(spec.estimator, read)
  if (spec.kind === 'ensemble') {
    await Promise.all([spec.global, ...Object.values(spec.surfaces)].map((model) => loadEstimator(model, read)))
  }
  return spec
}

export async function loadModel(read) {
  const model = await read('model.json')
  return { ...model, estimator: await loadEstimator(structuredClone(model.estimator), read) }
}

function treeProbability(tree, input) {
  let node = tree[0]
  while (Array.isArray(node)) {
    const [feature, threshold, left, right] = node
    node = tree[input[feature] <= threshold ? left : right]
  }
  return node
}

function leafMargin(node, input) {
  while (Array.isArray(node)) {
    node = input[node[0]] < Math.fround(node[1]) ? node[2] : node[3]
  }
  return node
}

function interpolate(value, xs, ys) {
  if (value <= xs[0]) return ys[0]
  let low = 0
  let high = xs.length - 1
  if (value >= xs[high]) return ys[high]
  while (high - low > 1) {
    const middle = Math.floor((low + high) / 2)
    if (xs[middle] <= value) low = middle
    else high = middle
  }
  return ys[low] + (value - xs[low]) / (xs[high] - xs[low]) * (ys[high] - ys[low])
}

export function probabilityForEstimator(model, input) {
  switch (model.kind) {
    case 'forest': {
      const floats = input.map(Math.fround)
      return model.trees.reduce((sum, tree) => sum + treeProbability(tree, floats), 0) / model.trees.length
    }
    case 'boosted': {
      const floats = input.map(Math.fround)
      const intercept = Math.fround(Math.log(model.base / (1 - model.base)))
      const margin = model.trees.reduce((sum, tree) => Math.fround(sum + Math.fround(leafMargin(tree, floats))), intercept)
      return Math.fround(sigmoid(margin))
    }
    case 'neural': {
      const activate = {
        identity: (value) => value,
        relu: (value) => Math.max(0, value),
        tanh: Math.tanh,
        logistic: sigmoid,
      }[model.activation]
      const output = model.weights.reduce((layer, weights, index) =>
        model.biases[index].map((bias, col) => {
          const total = layer.reduce((sum, value, row) => sum + value * weights[row][col], bias)
          return index === model.weights.length - 1 ? sigmoid(total) : activate(total)
        }), input)
      return output[0]
    }
    case 'ensemble': {
      const surface = Math.round(input[model.surface_index])
      const global = probabilityForEstimator(model.global, input)
      const specialist = model.surfaces[surface] ? probabilityForEstimator(model.surfaces[surface], input) : global
      const meta = [global, specialist, ...[0, 1, 2, 3].map((value) => Number(value === surface))]
      return sigmoid(meta.reduce((sum, value, index) => sum + value * model.coef[index], model.intercept))
    }
    case 'calibrated': {
      const value = model.constant ?? interpolate(probabilityForEstimator(model.estimator, input), model.x, model.y)
      return Math.min(1 - 1e-7, Math.max(1e-7, value))
    }
    default:
      throw new Error('Unsupported prediction model')
  }
}

export function featureVector(features, players, matchups, first, second, surface, market) {
  const a = Object.hasOwn(players, first) ? players[first] : {}
  const b = Object.hasOwn(players, second) ? players[second] : {}
  const normalizedSurface = surface.trim().toLowerCase().replace(/\b\w/g, (letter) => letter.toUpperCase())
  const sa = a.surfaces?.[normalizedSurface] ?? {}
  const sb = b.surfaces?.[normalizedSurface] ?? {}
  const direct = Object.hasOwn(matchups, first) && Object.hasOwn(matchups[first], second)
  const reverse = Object.hasOwn(matchups, second) && Object.hasOwn(matchups[second], first)
  const h2h = direct ? matchups[first][second] : reverse ? matchups[second][first] : [0, 0, {}]
  const direction = direct ? 1 : -1
  const elo = (a.elo ?? 1500) - (b.elo ?? 1500)
  const surfaceElo = (sa.elo ?? 1500) - (sb.elo ?? 1500)
  const consecutive = (b.days ?? 0) - (a.days ?? 0)
  const minutes = (b.minutes ?? 0) - (a.minutes ?? 0)
  // MatchPredictor's defaults apply when the dashboard passes only the two names,
  // surface and, for scheduled matches, a de-vigged market probability.
  const encoded = { Hard: 0, Clay: 1, Grass: 2, Carpet: 3 }[normalizedSurface] ?? 0
  const speed = { Grass: 85, Hard: 60, Carpet: 78, Clay: 30 }[normalizedSurface] ?? 55
  const values = {
    elo_diff: elo, surface_elo_diff: surfaceElo,
    total_elo_diff: (a.elo ?? 1500) + (sa.elo ?? 1500) - ((b.elo ?? 1500) + (sb.elo ?? 1500)),
    h2h_diff: direction * h2h[0], form_diff: (a.form ?? .5) - (b.form ?? .5),
    rank_diff: 0, height_diff: 0, age_diff: 0,
    serve_point_diff: (a.serve ?? .62) - (b.serve ?? .62),
    return_win_diff: (a.return ?? 38) - (b.return ?? 38),
    surface_serve_strength_diff: (sa.serve ?? .62) - (sb.serve ?? .62),
    surface_return_strength_diff: (sa.return ?? .38) - (sb.return ?? .38),
    surface_strength_reliability_diff: (sa.reliability ?? 0) - (sb.reliability ?? 0),
    tiebreak_win_diff: (a.tiebreak ?? 50) - (b.tiebreak ?? 50),
    h2h_surface_diff: direction * (h2h[2][normalizedSurface] ?? 0), h2h_last3_diff: direction * h2h[1],
    days_consecutive_diff: consecutive, round_number: 3,
    rank_change_52w_diff: (a.rank_change ?? 0) - (b.rank_change ?? 0),
    momentum_diff: (a.momentum ?? 50) - (b.momentum ?? 50),
    fatigue_diff: consecutive * .5 + minutes / 300,
    travel_km_diff: 0, timezone_shift_diff: 0, minutes_7d_diff: minutes,
    previous_week_depth_diff: (b.depth ?? 0) - (a.depth ?? 0), qualifier_diff: 0,
    ranking_mismatch: 0, surface_speed: speed, handedness_matchup: 0, surface_enc: encoded,
    best_of: 3, mkt_prob_diff: market == null ? 0 : 2 * market - 1,
  }
  return features.map((feature) => {
    if (!Object.hasOwn(values, feature)) throw new Error('Unknown model feature: ' + feature)
    return values[feature]
  })
}

export function predict(model, players, matchups, first, second, surface, market) {
  // Zero-information guard: a player missing from the index contributes only
  // default features, so a match between two unknowns always yields the same
  // constant probability no matter who plays. Refuse instead of fabricating.
  if (!Object.hasOwn(players, first) && !Object.hasOwn(players, second)) return null
  const input = featureVector(model.features, players, matchups, first, second, surface, market)
  const value = probabilityForEstimator(model.estimator, input)
  return input[model.features.indexOf('ranking_mismatch')] >= .5 ? .5 + (value - .5) * .8 : value
}

