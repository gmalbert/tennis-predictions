const multiplier = 47026247687942121848144207491837523525n
const mask = (1n << 64n) - 1n

// NumPy PCG64 state for seed 42, the seed used by the original tournament tool.
export function drawRandom() {
  let state = 274674114334540486603088602300644985544n
  const increment = 332724090758049132448979897138935081983n
  return () => {
    state = BigInt.asUintN(128, state * multiplier + increment)
    const high = state >> 64n
    const bits = high ^ (state & mask)
    const rotation = state >> 122n
    const random = ((bits >> rotation) | (bits << ((64n - rotation) & 63n))) & mask
    return Number(random >> 11n) / 2 ** 53
  }
}

export function validDraw(entrants) {
  return entrants.length >= 2 && entrants.length <= 128 && (entrants.length & (entrants.length - 1)) === 0
    && new Set(entrants).size === entrants.length
}

export function simulateDraw(entrants, probability, runs) {
  if (!validDraw(entrants)) throw new Error('Select a power-of-two draw of 2–128 distinct players.')
  const random = drawRandom()
  const rounds = Math.log2(entrants.length)
  const reached = entrants.map(() => new Uint32Array(rounds + 1))
  const cached = entrants.map(() => new Float64Array(entrants.length).fill(NaN))
  const section = Math.max(1, entrants.length / 4)
  const current = new Uint8Array(entrants.length)
  for (let sim = 0; sim < runs; sim++) {
    for (let i = 0; i < entrants.length; i++) current[i] = i
    for (let round = 1, length = entrants.length; length > 1; round++, length /= 2) {
      for (let i = 0; i < length; i += 2) {
        const a = current[i]
        const b = current[i + 1]
        const p = Number.isNaN(cached[a][b]) ? (cached[a][b] = probability(entrants[a], entrants[b])) : cached[a][b]
        const winner = random() < p ? a : b
        reached[winner][round]++
        current[i / 2] = winner
      }
    }
  }
  const reach = (index, depth) => rounds > depth ? reached[index][rounds - depth] / runs : 1
  return entrants.map((player, index) => ({
    player, quarter: Math.min(4, Math.floor(index / section) + 1), quarterfinal: reach(index, 3),
    semifinal: reach(index, 2), finalist: reach(index, 1), champion: reach(index, 0),
  })).sort((a, b) => b.champion - a.champion)
}

export function projectedPath(entrants, target, probability) {
  const rows = []
  let current = entrants
  for (let round = 1; current.length > 1 && current.includes(target); round++) {
    const next = []
    for (let i = 0; i < current.length; i += 2) {
      const [a, b] = current.slice(i, i + 2)
      const chance = probability(a, b)
      next.push(chance >= .5 ? a : b)
      if (a === target || b === target) {
        const win = a === target ? chance : 1 - chance
        rows.push({ round, opponent: a === target ? b : a, win_probability: win, favored: win >= .5 })
      }
    }
    current = next
  }
  return rows
}

