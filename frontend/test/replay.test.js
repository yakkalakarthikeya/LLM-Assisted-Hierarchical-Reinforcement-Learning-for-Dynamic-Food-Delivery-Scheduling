import test from 'node:test'
import assert from 'node:assert/strict'
import { advance, snapshot, along } from '../src/model.js'

const point = [0, 0]
const approach = { points: [point, [0, 2], [1, 2]], lengths: [2, 1] }
const delivery = {
  points: [
    [1, 2],
    [2, 2],
  ],
  lengths: [1],
}
const route = {
  departure: 0,
  pickup_arrival: 3,
  pickup: 5,
  finish: 6,
  approach,
  delivery,
  restaurant: [1, 2],
  customer: [2, 2],
}
const e = {
  traffic: [1, 2, 3, 5],
  orders: [1, 2].map((id) => ({ id, arrival: 0, completed: 6 })),
  riders: [1, 2].map((id) => ({ id, point })),
  decisions: [1, 2].map((id) => ({ order: id, rider: id, time: 0, route, finish: 6 })),
  duration: 6,
  events: [
    [0, 'dispatch', 'first', 0],
    [0, 'dispatch', 'second', 1],
  ],
}

test('step through simultaneous assignments without leaking future dispatches', () => {
  const s = snapshot(e, 0, 0)
  assert.equal(s.events.length, 1)
  assert.equal(s.pending, 1)
  assert.equal(s.riders[1].state, 'available')
  const step = advance(e, { time: 0, index: 0, hold: 0 }, 0.1)
  assert.equal(step.index, 1)
  assert.equal(step.time, 0)
  assert.equal(snapshot(e, 1, 0).pending, 0)
})
test('travel follows segment lengths, waits for pickup and ends at the customer', () => {
  assert.deepEqual(along(approach, 1 / 3), [0, 1])
  assert.deepEqual(snapshot(e, 1, 2.5).riders[0].point, [0.5, 2])
  assert.equal(snapshot(e, 1, 4).riders[0].state, 'waiting')
  assert.deepEqual(snapshot(e, 1, 5.5).riders[1].point, [1.5, 2])
  const end = snapshot(e, 1, 6)
  assert.equal(end.delivered.length, 2)
  assert.equal(end.riders[1].state, 'available')
  assert.deepEqual(end.riders[1].point, route.customer)
})
test('replay handles empty episodes, outages, expiry and simulated traffic', () => {
  const empty = {
    ...e,
    decisions: [],
    riders: [{ id: 1, point, outage: [2, 5] }],
    orders: [{ id: 2, arrival: 1, unserved: 4 }],
  }
  const step = advance(empty, { time: 0, index: -1, hold: 0 }, 4)
  const state = snapshot(empty, step.index, step.time)
  assert.equal(state.unserved, 1)
  assert.equal(state.riders[0].state, 'offline')
  assert.equal(state.traffic, 2)
  assert.equal(advance(empty, step, 20).time, 6)
})
