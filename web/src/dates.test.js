import assert from 'node:assert/strict'
import test from 'node:test'
import { localDay } from './dates.js'

test('localDay reports the local calendar day, not the UTC day', () => {
  // Wall-clock times constructed locally must keep their local day even just
  // after midnight and just before the next one.
  assert.equal(localDay(new Date(2026, 11, 7, 0, 30)), '2026-12-07')
  assert.equal(localDay(new Date(2026, 11, 7, 23, 30)), '2026-12-07')
  assert.equal(localDay(new Date(2026, 11, 8, 0, 30)), '2026-12-08')
})

test('localDay resolves offset timestamps to the local day of the instant', () => {
  // 2026-12-08T04:30:00Z is December 7 evening in the Americas and December 8
  // in Europe; the expected answer depends only on the runner's own timezone.
  const instant = new Date('2026-12-08T04:30:00Z')
  const expected = [
    instant.getFullYear(),
    String(instant.getMonth() + 1).padStart(2, '0'),
    String(instant.getDate()).padStart(2, '0'),
  ].join('-')
  assert.equal(localDay('2026-12-08T04:30:00Z'), expected)
  assert.equal(localDay('2026-12-07T23:30:00-05:00'), expected)
})

test('localDay defaults to now and rejects invalid input', () => {
  assert.match(localDay(), /^\d{4}-\d{2}-\d{2}$/)
  assert.equal(localDay(null), null)
  assert.equal(localDay('not a timestamp'), null)
})
