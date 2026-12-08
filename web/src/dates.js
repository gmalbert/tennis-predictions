/** Local calendar day (YYYY-MM-DD) of a timestamp, defaulting to now.
 * Tournament rows carry timezone-aware start times, so "today" must be judged
 * in the visitor's browser, not in UTC. Returns null for missing/invalid input. */
export function localDay(value = new Date()) {
  if (value == null) return null
  const date = value instanceof Date ? value : new Date(value)
  if (Number.isNaN(date.getTime())) return null
  const month = String(date.getMonth() + 1).padStart(2, '0')
  const day = String(date.getDate()).padStart(2, '0')
  return `${date.getFullYear()}-${month}-${day}`
}
