export const names = {
  overall: 'All scenarios',
  keyword: 'Hierarchical PPO · keywords',
  keyword_no_scarcity: 'Keyword PPO without scarcity',
  llm: 'Hierarchical PPO · LLM',
  on_time_all_percent: 'On-time deliveries / all orders (%)',
  batch: '50-order batch',
  normal: 'Normal demand',
  low: 'Low demand',
  peak: 'Peak demand',
  shortage: 'Rider shortage',
  tight_deadlines: 'Tight deadlines',
  urgency: 'Archived demand scenario',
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
  fixed: 'Fixed priority',
  matching: 'Rolling matching',
  greedy: 'Greedy',
  fallback: 'Mock context',
  neutral: 'Context off',
  cached: 'Cached API',
  api: 'API context',
  pending: 'Waiting',
  reserved: 'Reserved',
  assigned: 'To pickup',
  picked_up: 'To customer',
  waiting: 'At restaurant',
  completed: 'Delivered',
  unserved: 'Unserved',
  available: 'Available',
  offline: 'Offline',
  no_feasible_rider: 'No eligible rider',
  arrival: 'Order arrived',
  dispatch: 'Dispatched',
  reservation: 'Reserved for next trip',
  delivery: 'Delivered',
  deadline: 'Deadline reached',
  ready: 'Food ready',
  start_reserved: 'Reserved trip started',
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
export function riderAvailability(r) {
  if (r.reserved_order) return 'Next ' + oid(r.reserved_order)
  if (r.available) return 'Free now'
  if (r.state === 'offline') return 'Offline'
  return r.current_order ? 'After ' + oid(r.current_order) : label(r.state)
}
const pad = (number) => String(number).padStart(2, '0')
const clockSeconds = (minutes) => Math.max(0, Math.floor(minutes * 60 + 1e-8))
export function clock(minutes) {
  if (!Number.isFinite(minutes)) return '—'
  const total = clockSeconds(minutes)
  const hours = Math.floor(total / 3600)
  return (hours ? hours + 'h ' : '') + pad(Math.floor(total / 60) % 60) + 'm ' + pad(total % 60) + 's'
}
export function duration(minutes) {
  if (!Number.isFinite(minutes)) return '—'
  const total = Math.max(0, Math.round(minutes * 60))
  const hours = Math.floor(total / 3600)
  const mins = Math.floor(total / 60) % 60
  const seconds = total % 60
  return [hours ? hours + ' hr' : '', hours || mins ? mins + ' min' : '', seconds + ' sec']
    .filter(Boolean).join(' ')
}
export function timeBetween(start, end) {
  if (!Number.isFinite(start) || !Number.isFinite(end)) return '—'
  return duration((clockSeconds(end) - clockSeconds(start)) / 60)
}
export const learned = ['hierarchical', 'single', 'numeric', 'no_scarcity']
export const isDual = (algo) => learned.includes(algo) && algo !== 'single'
export const settingsDefault = {
  scenario: 'batch',
  orders: 50,
  riders: 5,
  seed: 155,
  algorithm: 'hierarchical',
  checkpoint: 'hyderabad_reservations_hierarchical.pt',
}
export const preferred = (models, mode) =>
  models.find((m) => m.name === 'hyderabad_reservations_' + mode + '.pt')?.name ||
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
  return t < r.departure
    ? 'reserved'
    : t >= r.finish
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
    const d = trips.findLast((d) => d.route.departure <= time)
    const reserved = trips.find((d) => d.route.departure > time)
    const active = d && time < d.finish
    const away = r.outage && time >= r.outage[0] && time < r.outage[1]
    return {
      ...r,
      point: d ? riderPoint(d.route, time) : r.point,
      active: active ? d : null,
      reserved: reserved || null,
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
    late: delivered.filter((o) => o.completed > o.deadline).length,
    time,
    index,
    d: decisions.at(-1),
    traffic: base * (time >= start && time < end ? peak : 1),
    events: e.events.filter(([t, , , i]) => t <= time && i <= index).reverse(),
    pending: orders.filter((o) => o.state === 'pending').length,
    reserved: orders.filter((o) => o.state === 'reserved').length,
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
