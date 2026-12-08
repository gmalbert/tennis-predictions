const clamp = (value, min = 0, max = 1) => Math.min(max, Math.max(min, value))
const accumulate = (map, key, value) => map.set(key, (map.get(key) ?? 0) + value)

export function holdProbability(p) {
  const q = 1 - p
  return clamp(p ** 4 * (1 + 4 * q + 10 * q ** 2) + 20 * p ** 3 * q ** 3 * p * p / (1 - 2 * p * q))
}

function tiebreakServer(point, first) {
  return point === 0 || Math.floor((point - 1) / 2) % 2 ? first : 1 - first
}

export function tiebreakWin(p1, p2, first) {
  const pointProbability = (index) => tiebreakServer(index, first) === 0 ? p1 : 1 - p2
  let states = new Map([[0, 1]])
  let win = 0
  for (let point = 0; point < 80 && states.size; point++) {
    const next = new Map()
    const p = pointProbability(point)
    for (const [a, mass] of states) {
      const b = point - a
      for (const [na, nb, branch] of [[a + 1, b, p], [a, b + 1, 1 - p]]) {
        if (Math.max(na, nb) >= 7 && Math.abs(na - nb) >= 2) {
          if (na > nb) win += mass * branch
        } else {
          accumulate(next, na, mass * branch)
        }
      }
    }
    states = next
  }
  for (const [a, mass] of states) {
    const p = pointProbability(80)
    const q = pointProbability(81)
    const winTwo = p * q
    const loseTwo = (1 - p) * (1 - q)
    const deuce = winTwo + loseTwo ? winTwo / (winTwo + loseTwo) : .5
    win += mass * clamp(deuce + .5 * clamp(a - 40, -1, 1))
  }
  return clamp(win)
}

function setScores(p1, p2, first) {
  const hold = [holdProbability(p1), 1 - holdProbability(p2)]
  const result = new Map()
  let states = new Map([[0, 1]])
  for (let played = 0; states.size; played++) {
    const server = played % 2 ? 1 - first : first
    const next = new Map()
    for (const [a, mass] of states) {
      const b = played - a
      if (a === 6 && b === 6) {
        const p = tiebreakWin(p1, p2, server)
        accumulate(result, '7-6', mass * p)
        accumulate(result, '6-7', mass * (1 - p))
      } else {
        for (const [na, nb, branch] of [[a + 1, b, hold[server]], [a, b + 1, 1 - hold[server]]]) {
          if (Math.max(na, nb) >= 6 && Math.abs(na - nb) >= 2) {
            accumulate(result, na + '-' + nb, mass * branch)
          } else {
            accumulate(next, na, mass * branch)
          }
        }
      }
    }
    states = next
  }
  return result
}

function choose(n, k) {
  let value = 1
  for (let i = 1; i <= k; i++) value = value * (n - i + 1) / i
  return value
}

export function matchDistribution(p1, p2, bestOf) {
  const needed = Math.floor(bestOf / 2) + 1
  const scores = new Map()
  for (const starter of [0, 1]) {
    for (const [score, value] of setScores(p1, p2, starter)) accumulate(scores, score, value / 2)
  }
  let setWin = 0
  let games = 0
  for (const [score, prob] of scores) {
    const [a, b] = score.split('-').map(Number)
    if (a > b) setWin += prob
    games += (a + b) * prob
  }
  const matchScores = new Map()
  let matchWin = 0
  let sets = 0
  for (const player of [0, 1]) {
    const win = player === 0 ? setWin : 1 - setWin
    for (let lost = 0; lost < needed; lost++) {
      const score = player === 0 ? [needed, lost] : [lost, needed]
      const probability = choose(needed + lost - 1, lost) * win ** needed * (1 - win) ** lost
      matchScores.set(score.join('-'), probability)
      sets += probability * (needed + lost)
      if (player === 0) matchWin += probability
    }
  }
  const p1Straight = matchScores.get(needed + '-0')
  return {
    needed, setWin, matchWin, p1Straight,
    straight: p1Straight + matchScores.get('0-' + needed),
    games: games * sets, matchScores, setScores: scores,
  }
}

export function stateProbability(setWin, needed, won, lost) {
  if (won >= needed) return 1
  if (lost >= needed) return 0
  return setWin * stateProbability(setWin, needed, won + 1, lost)
    + (1 - setWin) * stateProbability(setWin, needed, won, lost + 1)
}

export function participation(prob, risk1, risk2) {
  const complete = (1 - risk1) * (1 - risk2)
  return { complete, unconditional: complete * prob + (1 - risk1) * risk2 + .5 * risk1 * risk2 }
}

