export const names = {
  batch: '50-order batch',
  normal: 'Normal demand',
  low: 'Low demand',
  peak: 'Peak demand',
  shortage: 'Rider shortage',
  urgency: 'Urgency competition',
  traffic: 'Traffic disruption',
  prep_delay: 'Kitchen delays',
  mixed: 'Mixed disruption',
  unseen: 'Unseen demand',
  hierarchical: 'Hierarchical PPO',
  numeric: 'Numeric PPO',
  no_scarcity: 'PPO without scarcity',
  single: 'Single PPO',
  fcfs: 'First come, first served',
  edf: 'Earliest deadline',
  fixed: 'Fixed urgency',
  matching: 'Rolling matching',
  greedy: 'Greedy',
  fallback: 'Mock context',
  neutral: 'Context off',
  cached: 'Cached API',
  api: 'API context',
  pending: 'Waiting',
  assigned: 'To pickup',
  picked_up: 'To customer',
  waiting: 'At restaurant',
  completed: 'Delivered',
  unserved: 'Unserved',
  available: 'Available',
  offline: 'Offline',
  no_feasible_rider: 'No eligible rider',
  episode_cutoff: 'Episode ended',
  policy_not_selected: 'Passed over before expiry',
  arrival: 'Order arrived',
  dispatch: 'Dispatched',
  delivery: 'Delivered',
  expiry: 'Expired',
  deadline: 'Deadline reached',
  ready: 'Food ready',
  cutoff: 'Queue closed',
  pickup: 'Picked up',
  at_restaurant: 'Arrived at restaurant',
  traffic_change: 'Traffic changed',
  no_feasible: 'No eligible rider',
  rider_offline: 'Rider offline',
  rider_online: 'Rider returned',
}
export const label = (k) => names[k] || (k || '').replaceAll('_', ' ').replace(/^./, (c) => c.toUpperCase())
export const amount = (n, digits = 1) => (n == null || !Number.isFinite(+n) ? '—' : (+n).toFixed(digits))
export const pct = (p, d = 2) => (p == null ? '—' : amount(100 * p, d) + '%')
export const num = (id) => String(Number(id.slice(1))).padStart(2, '0')
export const oid = (id) => '#' + num(id)
export const rid = (id) => 'R' + num(id)
export const clock = (min) =>
  [Math.floor(min), Math.floor(min * 60) % 60].map((n) => String(n).padStart(2, '0')).join(':')
export const learned = ['hierarchical', 'single', 'numeric', 'no_scarcity']
export const isDual = (algo) => learned.includes(algo) && algo !== 'single'
export const settingsDefault = {
  scenario: 'batch',
  orders: 50,
  riders: 5,
  seed: 103,
  algorithm: 'hierarchical',
  checkpoint: 'hyderabad_hierarchical.pt',
}
export const preferred = (models, mode) =>
  models.find((m) => m.name === 'hyderabad_' + mode + '.pt')?.name ||
  models.find((m) => m.mode === mode)?.name ||
  ''
export async function api(url, body) {
  const res = await fetch(
    '/api/' + url,
    body === undefined
      ? {}
      : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) },
  )
  const data = await res.json()
  if (!res.ok) throw new Error(data.error || 'The request failed.')
  return data
}
export function along(path, t) {
  const { points, lengths } = path
  let km = lengths.reduce((s, x) => s + x, 0) * Math.min(1, Math.max(0, t))
  for (let i = 0; i < lengths.length; i++) {
    if (km <= lengths[i]) {
      const f = km / lengths[i]
      return points[i].map((p, j) => p + (points[i + 1][j] - p) * f)
    }
    km -= lengths[i]
  }
  return points.at(-1)
}
function riderPoint(r, t) {
  if (t < r.pickup_arrival) return along(r.approach, (t - r.departure) / (r.pickup_arrival - r.departure))
  if (t < r.pickup) return r.restaurant
  if (t < r.finish) return along(r.delivery, (t - r.pickup) / (r.finish - r.pickup))
  return r.customer
}
function phase(r, t) {
  return t >= r.finish
    ? 'completed'
    : t >= r.pickup
      ? 'picked_up'
      : t >= r.pickup_arrival
        ? 'waiting'
        : 'assigned'
}
export function snapshot(e, index, time) {
  const decisions = e.decisions.slice(0, index + 1)
  const orders = e.orders
    .filter((o) => o.arrival <= time)
    .map((o) => {
      const d = decisions.find((d) => d.order === o.id)
      const state = d
        ? phase(d.route, time)
        : o.unserved != null && o.unserved <= time
          ? 'unserved'
          : 'pending'
      return { ...o, d, state }
    })
  const riders = e.riders.map((r) => {
    const trips = decisions.filter((d) => d.rider === r.id)
    const d = trips.at(-1)
    const active = d && time < d.finish
    const away = r.outage && time >= r.outage[0] && time < r.outage[1]
    return {
      ...r,
      point: d ? riderPoint(d.route, time) : r.point,
      active: active ? d : null,
      trips: trips.length,
      state: active ? phase(d.route, time) : away ? 'offline' : 'available',
    }
  })
  const delivered = orders.filter((o) => o.state === 'completed')
  const [base, peak, start, end] = e.traffic
  return {
    orders,
    riders,
    delivered,
    time,
    index,
    d: decisions.at(-1),
    traffic: base * (time >= start && time < end ? peak : 1),
    events: e.events.filter(([t, , , i]) => t <= time && i <= index).reverse(),
    pending: orders.filter((o) => o.state === 'pending').length,
    unserved: orders.filter((o) => o.state === 'unserved').length,
  }
}

// Hold identical timestamps at distinct decision indices so each PPO choice can be inspected.
export function advance(e, step, elapsed) {
  const { index, time, hold } = step
  if (hold > 0) return { ...step, hold: Math.max(0, hold - elapsed) }
  const next = e.decisions[index + 1]
  if (next && time + elapsed >= next.time) return { index: index + 1, time: next.time, hold: 2 }
  return { index, time: Math.min(e.duration, time + elapsed), hold: 0 }
}
