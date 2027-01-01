import React, { useState } from 'react'
import { ArrowRight, Check, Search, ArrowLeft } from 'lucide-react'
import { Pager, AgentTitle, Empty, ReservationSummary } from './ui'
import { amount, clock, duration, timeBetween, pct, label, oid, rid, isDual, learned, riderAvailability } from './model'

export function Ranking({ e, d, order, peek }) {
  const [filter, set] = useState('all'),
    [search, find] = useState('')
  const probs = learned.includes(e.algorithm),
    dual = isDual(e.algorithm)
  const candidates = order ? d.orders : d.riders,
    format = order ? oid : rid
  const ranked = [...candidates].sort(
    (a, b) => Number(b.feasible) - Number(a.feasible) || b.probability - a.probability,
  )
  const selected = order ? d.order : d.rider,
    winner = candidates.find((x) => x.id === selected)
  const count = ranked.filter((x) => x.feasible).length
  const visible = ranked.filter(
    (x) =>
      (filter === 'all' || x.feasible === (filter === 'eligible')) &&
      format(x.id).toLowerCase().includes(search.toLowerCase()),
  )
  const second = ranked[1]
  return (
    <section className={'card rank ' + (order ? 'purple' : 'teal')}>
      <AgentTitle e={e} order={order}>
        <span className="picked">{format(selected)}</span>
      </AgentTitle>
      <p>
        {order
          ? 'Each order needs at least one eligible rider.'
          : 'Countdowns start at this decision. Pickup estimates include the current trip and travel from its drop-off.'}
      </p>
      <div className="summaryBand">
        <div>
          <span>Considered</span>
          <b>{candidates.length}</b>
        </div>
        <ArrowRight />
        <div>
          <span>Eligible</span>
          <b>{count}</b>
        </div>
        <ArrowRight />
        <div>
          <span>Selected</span>
          <b>
            {format(selected)} {probs && <small>· {pct(winner.probability, 4)}</small>}
          </b>
        </div>
      </div>
      <div className="row split options">
        <div className="chips">
          {['all', 'eligible', 'masked'].map((k, i) => (
            <button key={k} className={filter === k ? 'on' : ''} onClick={() => set(k)}>
              {label(k)} {[candidates.length, count, candidates.length - count][i]}
            </button>
          ))}
        </div>
        <label className="search">
          <Search size={14} />
          <input
            aria-label={order ? 'Find order' : 'Find rider'}
            value={search}
            onChange={(ev) => find(ev.target.value)}
            placeholder="Find ID"
          />
        </label>
      </div>
      <div className="scrollRank">
        <table>
          <thead>
            <tr>
              <th>{order ? 'Order' : 'Rider'}</th>
              {order ? (
                <>
                  <th>Deadline</th>
                  <th>Delivery in</th>
                  <th>Riders</th>
                </>
              ) : (
                <>
                  <th>Availability</th>
                  <th>Pickup in</th>
                  <th>Delivery in</th>
                </>
              )}
              <th>{probs ? 'Policy probability' : 'Eligibility'}</th>
            </tr>
          </thead>
          <tbody>
            {visible.map((x) => (
              <tr
                key={x.id}
                className={x.id === selected ? 'best' : ''}
                onClick={() => peek(order ? 'order' : 'rider', x)}
              >
                <td>
                  <button className="link">
                    {format(x.id)} {x.id === selected && <Check size={14} />}
                  </button>
                </td>
                <td>
                  {order
                    ? x.deadline < d.time
                      ? timeBetween(x.deadline, d.time) + ' past'
                      : 'In ' + timeBetween(d.time, x.deadline)
                    : riderAvailability(x)}
                </td>
                {order && <td>{timeBetween(d.time, x.best_finish)}</td>}
                {!order && <td>{duration(x.pickup_in)}</td>}
                <td>{order ? x.feasible_riders : duration(x.eta)}</td>
                <td>
                  {!x.feasible ? (
                    <span className="dim">{order ? 'No eligible rider' : x.reason}</span>
                  ) : probs ? (
                    <div className="row barCell">
                      <span className="bar">
                        <i style={{ width: (x.probability / ranked[0].probability) * 100 + '%' }} />
                      </span>
                      {pct(x.probability, 4)}
                    </div>
                  ) : (
                    'Eligible'
                  )}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
        {!visible.length && <p>No candidates match this filter.</p>}
      </div>
      <p className="foot">
        {dual
          ? count === 1
            ? 'Only one candidate was eligible.'
            : format(selected) +
              ' led ' +
              format(second.id) +
              ' by ' +
              amount((winner.probability - second.probability) * 100, 5) +
              ' percentage points.'
          : 'Select a row to inspect its inputs.'}
        {probs ? ' Bars are relative to the largest probability.' : ''}
      </p>
    </section>
  )
}

export default function Decisions({ e, s, jump, peek, back, initial }) {
  const [view, select] = useState(initial)
  const d = s.d
  if (!d) return <Empty e={e} />
  const order = e.orders.find((o) => o.id === d.order),
    ctx = d.context
  const dual = isDual(e.algorithm)
  return (
    <>
      <div className="pageTitle">
        <div>
          <h1>Decision explorer</h1>
          <p>
            {label(e.algorithm)} · Simulation time {clock(d.time)} · Deadline {clock(order.deadline)}
          </p>
        </div>
        <div className="row controls">
          <button onClick={back}>
            <ArrowLeft size={16} />
            Simulation
          </button>
          <Pager {...{ e, s, jump }} />
        </div>
      </div>
      <div className="card explanation">
        <div className="flow">
          {[
            ['both', 'Full decision'],
            ['order', dual ? '1. Select order' : 'Orders'],
            ['rider', dual ? '2. Assign rider' : 'Riders'],
            ['outcome', 'Route & reward'],
          ].map(([key, name]) => (
            <button key={key} className={view === key ? 'on' : ''} onClick={() => select(key)}>
              {name}
            </button>
          ))}
        </div>
        <p>
          {dual
            ? 'Agent 1 scores waiting orders. Agent 2 scores riders for the chosen order. Each agent masks invalid options, converts the remaining scores to probabilities and chooses the highest.'
            : e.algorithm === 'single'
              ? 'Single PPO chooses one order–rider pair. The tables show the order totals and conditional rider probabilities.'
              : label(e.algorithm) +
                ' uses a scheduling rule. There are no PPO probabilities for this decision.'}
        </p>
        <ReservationSummary d={d} />
      </div>
      {view !== 'outcome' && (
        <div className={view === 'both' ? 'grid even' : 'singleRank'}>
          {view !== 'rider' && <Ranking key={'o' + s.index} {...{ e, d, peek }} order />}
          {view !== 'order' && <Ranking key={'r' + s.index} {...{ e, d, peek }} />}
        </div>
      )}
      {(view === 'outcome' || view === 'both') && (
        <div className="grid even">
          <section className="card inset">
            <h2>Route &amp; outcome</h2>
            <div className="journey">
              {[
                [d.reserved ? 'Reserved' : 'Dispatch', d.time],
                [d.reserved ? 'Trip started' : 'At restaurant', d.reserved ? d.route.departure : d.route.pickup_arrival],
                ['Food picked up', d.route.pickup],
                ['Delivered', order.completed],
              ].map(([k, v]) => (
                <div key={k}>
                  <b>{clock(v)}</b>
                  <span>{k}</span>
                </div>
              ))}
            </div>
            <p>
              Order {oid(d.order)} · {rid(d.rider)} · {amount(d.distance, 2)} km · Due at{' '}
              {clock(order.deadline)} ·{' '}
              {order.completed <= order.deadline
                ? 'On time'
                : timeBetween(order.deadline, order.completed) + ' late'}
            </p>
            <h3>Reward to next decision · {amount(d.reward, 3)}</h3>
            <div className="pairs">
              {Object.entries(d.components).map(([k, v]) => (
                <div key={k}>
                  <span>{label(k)}</span>
                  <b>{amount(v, 4)}</b>
                </div>
              ))}
            </div>
            <p>
              Recorded episode outcome. Reward changes cover all orders between {clock(d.time)} and{' '}
              {clock(d.rewardEnd)}.
            </p>
          </section>
          <section className="card inset">
            <div className="row split">
              <h2>Context for {oid(d.order)}</h2>
              <span className="tag">{label(ctx.parsed?.source)}</span>
            </div>
            <p>{order.messages.join(' ')}</p>
            <strong>{ctx.parsed?.summary}</strong>
            <div className="pairs">
              {[
                'delay_risk',
                'pickup_disruption',
                'exception_flag',
                'confidence',
              ].map((k) => (
                <div key={k}>
                  <span>{label(k)}</span>
                  <b>{amount(ctx.parsed?.[k], 2)}</b>
                </div>
              ))}
            </div>
            <p>
              {label(ctx.validation)} · {amount(ctx.latency_ms, 2)} ms
            </p>
            <details>
              <summary>Request and validation record</summary>
              <pre>{JSON.stringify(ctx, null, 2)}</pre>
            </details>
          </section>
        </div>
      )}
      <p className="foot">
        Select a row to inspect recorded inputs. Policy probabilities describe the choice distribution. They
        do not measure how much each input influenced the result.
      </p>
    </>
  )
}
