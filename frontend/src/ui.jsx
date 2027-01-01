import React, { useEffect, useRef } from 'react'
import { X, ChevronLeft, ChevronRight, ArrowRight, Bike, Info } from 'lucide-react'
import { amount, label, num, oid, pct, rid, isDual, learned, clock, duration, timeBetween, riderAvailability } from './model'

export function IconButton({ title, icon: Icon, ...props }) {
  return (
    <button type="button" aria-label={title} title={title} className="icon" {...props}>
      <Icon size={17} />
    </button>
  )
}
export function Field({ label: caption, children }) {
  return (
    <label className="field">
      <span>{caption}</span>
      {children}
    </label>
  )
}
export function Select({ items, ...props }) {
  return (
    <select {...props}>
      {items.map((k) => (
        <option value={k} key={k}>
          {label(k)}
        </option>
      ))}
    </select>
  )
}
export function Modal({ title, close, children, wide = false }) {
  const ref = useRef()
  useEffect(() => {
    const el = ref.current
    el.showModal()
    return () => el.close()
  }, [])
  return (
    <dialog
      ref={ref}
      aria-label={title}
      className={wide ? 'wide' : ''}
      onCancel={(e) => {
        e.preventDefault()
        close()
      }}
      onClick={(e) => {
        if (e.target === ref.current) close()
      }}
    >
      <div className="sheet">
        <div className="row split modalTitle">
          <h2>{title}</h2>
          <IconButton title="Close" icon={X} onClick={close} />
        </div>
        {children}
      </div>
    </dialog>
  )
}
export function Pager({ e, s, jump }) {
  return (
    <div className="pager row">
      <IconButton
        title="Previous decision"
        icon={ChevronLeft}
        onClick={() => jump(s.index - 1)}
        disabled={s.index <= 0}
      />
      <select aria-label="Decision number" value={s.index} onChange={(ev) => jump(+ev.target.value)}>
        {e.decisions.map((d, i) => (
          <option value={i} key={i}>
            {i + 1} / {e.decisions.length}
          </option>
        ))}
      </select>
      <IconButton
        title="Next decision"
        icon={ChevronRight}
        onClick={() => jump(s.index + 1)}
        disabled={s.index >= e.decisions.length - 1}
      />
    </div>
  )
}
export function stage(e, order) {
  return isDual(e.algorithm)
    ? 'Agent ' + (order ? '1' : '2')
    : e.algorithm === 'single'
      ? 'Pair PPO'
      : 'Rule'
}
export function AgentTitle({ e, order = false, children }) {
  return (
    <div className={'agentTitle row ' + (order ? 'purple' : 'teal')}>
      <span className="tag">{stage(e, order)}</span>
      <h3>{order ? 'Order selection' : 'Rider assignment'}</h3>
      {children}
    </div>
  )
}
export function Empty({ e }) {
  return (
    <div className="card empty">
      <Info size={24} />
      <h3>No eligible pairs</h3>
      <p>
        None of the {e.orders.length} orders has a rider with an eligible route under the configured operating limits.
      </p>
    </div>
  )
}
export function ReservationSummary({ d }) {
  if (!d.reserved) return null
  const rider = d.riders.find((r) => r.id === d.rider)
  const gain = d.idlePickup == null ? null : d.idlePickup - d.route.pickup
  const gainLabel = gain != null && gain < 1 / 60 ? 'less than 1 sec' : duration(gain)
  return (
    <div className="reservationSummary">
      <strong>{oid(d.order)} reserved for {rid(d.rider)} after {oid(rider.current_order)}</strong>
      <span>
        Pickup in <b>{timeBetween(d.route.departure, d.route.pickup)}</b> after the reserved trip starts
      </span>
      <span>
        Simulation clock · Start {clock(d.route.departure)} · Pickup {clock(d.route.pickup)} · Delivery {clock(d.finish)}
      </span>
      <span>
        {gain == null
          ? 'No eligible idle rider at this decision.'
          : 'Pickup ' + gainLabel + ' sooner than the fastest idle rider.'}
      </span>
    </div>
  )
}
export function AgentPanel({ e, s, jump, inspect, peek, walk, openAgents }) {
  const { d } = s
  if (!d)
    return (
      <div className="decisions">
        <Empty e={e} />
      </div>
    )
  const chosen = d.orders.find((o) => o.id === d.order)
  const ok = d.orders.filter((o) => o.feasible).length
  const probs = learned.includes(e.algorithm)
  const multi = isDual(e.algorithm)
  const comparisonIndex = e.decisions.findIndex((decision) => decision.reserved && decision.idlePickup != null)
  const reservationIndex = comparisonIndex >= 0 ? comparisonIndex : e.decisions.findIndex((decision) => decision.reserved)
  return (
    <section className="card decisions">
      <div className="cardHead">
        <h2>{multi ? 'Agent decisions' : 'Dispatch decision'}</h2>
        <Pager {...{ e, s, jump }} />
      </div>
      <div className="stage purple">
        <AgentTitle e={e} order>
          <strong className="picked">
            {oid(d.order)} {multi && <small>· {pct(chosen.probability, 3)}</small>}
          </strong>
        </AgentTitle>
        <div className="stageText">
          {d.orders.length} before dispatch <i /> {ok} eligible <i /> {d.orders.length - ok} masked
        </div>
        <div className="ordersGrid" aria-label="Orders before dispatch">
          {d.orders.map((o) => (
            <button
              key={o.id}
              aria-label={'Order ' + oid(o.id) + (o.id === chosen.id ? ', selected' : '')}
              className={'cell ' + (o.id === chosen.id ? 'chosen' : o.feasible ? '' : 'excluded')}
              onClick={() => peek('order', o)}
              title={
                oid(o.id) +
                ' · ' +
                (o.feasible ? (probs ? pct(o.probability, 5) : 'Eligible') : 'No eligible rider')
              }
            >
              {num(o.id)}
            </button>
          ))}
        </div>
        <div className="key row">
          <span>
            <b />
            Selected
          </span>
          <span>
            <b />
            Eligible
          </span>
          <span>
            <b />
            Masked
          </span>
          <button className="link purple" onClick={() => inspect('both')}>
            {probs ? 'See rankings' : 'See candidates'} <ArrowRight size={14} />
          </button>
        </div>
      </div>
      <div className="stage teal">
        <AgentTitle e={e}>
          <strong className="picked">{rid(d.rider)}</strong>
        </AgentTitle>
        <div className="stageText">
          {chosen.feasible_riders} of {d.riders.length} riders eligible for order {oid(d.order)}
        </div>
        <ReservationSummary d={d} />
        <div className="ridersGrid" style={{ '--cols': Math.min(d.riders.length, 6) }}>
          {d.riders.map((r) => (
            <button
              key={r.id}
              className={'riderTile ' + (r.id === d.rider ? 'chosen' : r.feasible ? '' : 'excluded')}
              onClick={() => peek('rider', r)}
              title={r.reason || rid(r.id) + ' · Pickup in ' + duration(r.pickup_in) + ' from decision'}
            >
              <span className="row">
                <Bike size={17} />
                {rid(r.id)}
              </span>
              <small>{riderAvailability(r)}</small>
              <small>
                {r.pickup_in == null ? '—' : 'Pickup in ' + duration(r.pickup_in)}
              </small>
              {r.feasible && probs && <small className="riderProbability">{pct(r.probability, 2)}</small>}
            </button>
          ))}
        </div>
        <div className="stageText note">
          {multi
            ? 'Agent 2 ranks eligible riders. A reservation uses the current trip’s drop-off as the next starting point.'
            : e.algorithm === 'single'
              ? 'Single PPO picks the highest-scoring pair.'
              : 'The selected rule chooses a feasible pair.'}
        </div>
        {reservationIndex >= 0 && !d.reserved && (
          <button className="link teal reservationJump" onClick={() => jump(reservationIndex)}>
            See a reservation <ArrowRight size={14} />
          </button>
        )}
      </div>
      <div className="decisionActions">
        <button className="breakdown" onClick={multi ? walk : () => inspect('both')}>
          {multi ? 'Walk through decision' : 'Explore decision'} <ArrowRight size={16} />
        </button>
        <button className="link" onClick={openAgents}>Agent walkthrough <ArrowRight size={14} /></button>
      </div>
    </section>
  )
}
export function Detail({ item, e, s, close }) {
  const { type, data: c } = item
  const order = type === 'order',
    d = s.d,
    selected = c.id === (order ? d.order : d.rider)
  const rows = order
    ? [
        ['Decision time (simulated)', clock(d.time)],
        ['Waiting', duration(c.age)],
        ['Deadline (simulation clock)', clock(c.deadline)],
        ['Time to deadline', d.time > c.deadline
          ? 'Passed by ' + timeBetween(c.deadline, d.time)
          : timeBetween(d.time, c.deadline)],
        ['Kitchen', c.remaining ? duration(c.remaining) + ' left' : 'Ready'],
        [
          'Earliest finish (simulation clock)',
          c.best_finish == null ? 'No rider within operating limits' : clock(c.best_finish),
        ],
        ['Earliest delivery from decision', timeBetween(d.time, c.best_finish)],
        ['Restaurant', c.restaurant],
        ['Eligible riders', c.eligible.map(rid).join(', ') || 'None'],
        ['State at dispatch', c.feasible ? 'Eligible' : 'No eligible rider'],
      ]
    : [
        ['State at dispatch', c.reason || 'Eligible'],
        ['Availability', riderAvailability(c)],
        ['Previous assignments', c.workload],
        ['To restaurant', c.pickup_km == null ? '—' : amount(c.pickup_km, 2) + ' km'],
        ['Decision time (simulated)', clock(d.time)],
        ['Pickup in (from decision)', duration(c.pickup_in)],
        ['Pickup (simulation clock)', c.pickup_in == null ? '—' : clock(d.time + c.pickup_in)],
        ['Delivery (simulation clock)', c.eta == null ? '—' : clock(d.time + c.eta)],
        ['Next available in (from decision)', duration(c.available_in)],
      ]
  return (
    <Modal
      title={(order ? 'Order ' + oid(c.id) : 'Rider ' + rid(c.id)) + ' · Decision ' + (s.index + 1)}
      close={close}
    >
      <div className={'detailBanner ' + (order ? 'purple' : 'teal')}>
        <strong>{selected ? 'Selected' : c.feasible ? 'Eligible · passed over' : 'Masked out'}</strong>
        {c.probability != null && <strong>{pct(c.probability, 5)}</strong>}
      </div>
      <div className="pairs">
        {rows.map(([a, b]) => (
          <div key={a}>
            <span>{a}</span>
            <b>{b}</b>
          </div>
        ))}
      </div>
      {order && <p>{e.orders.find((o) => o.id === c.id).messages.join(' ')}</p>}
      {order && !c.feasible && (
        <p>This order stays in the queue until a rider can take it.</p>
      )}
      {learned.includes(e.algorithm) && (
        <details>
          <summary>Normalized model inputs</summary>
          <p>
            These are recorded observations. The model uses them alongside the other candidates in the
            queue.
          </p>
          <div className="pairs">
            {Object.entries({
              ...d.globalInputs,
              ...(!order ? d.orders.find((o) => o.id === d.order).inputs : {}),
              ...c.inputs,
            }).map(([k, v]) => (
              <div key={k}>
                <span>{label(k)}</span>
                <b>{amount(v, 4)}</b>
              </div>
            ))}
          </div>
        </details>
      )}
    </Modal>
  )
}
