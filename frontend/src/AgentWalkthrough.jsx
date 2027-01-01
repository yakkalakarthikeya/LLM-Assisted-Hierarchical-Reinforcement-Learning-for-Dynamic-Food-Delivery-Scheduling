import React from 'react'
import { ArrowLeft, ArrowRight } from 'lucide-react'
import { Ranking } from './Decisions'
import { Empty, Field, Pager, ReservationSummary } from './ui'
import { amount, clock, isDual, label, learned, oid, pct, rid, snapshot, timeBetween } from './model'

function RiderQueue({ e, d, index }) {
  const { riders } = snapshot(e, index, d.time)
  return (
    <section className="card inset agentQueue">
      <h2>Rider queues after this decision</h2>
      <p>Each rider can carry out one trip and reserve one next trip.</p>
      <div className="tableWrap">
        <table>
          <thead>
            <tr>
              <th>Rider</th>
              <th>Active delivery</th>
              <th>Reserved next</th>
              <th>State when scored</th>
            </tr>
          </thead>
          <tbody>
            {riders.map((r) => {
              const candidate = d.riders.find((item) => item.id === r.id)
              return (
                <tr key={r.id} className={r.id === d.rider ? 'queueChosen' : ''}>
                  <th scope="row">{rid(r.id)}</th>
                  <td>
                    {r.active ? (
                      <><b>{oid(r.active.order)}</b><small>Finishes {clock(r.active.finish)}</small></>
                    ) : '—'}
                  </td>
                  <td>
                    {r.reserved ? (
                      <>
                        <b>{oid(r.reserved.order)}</b>
                        <small>Starts {clock(r.reserved.route.departure)}</small>
                        <small>Pickup in {timeBetween(r.reserved.route.departure, r.reserved.route.pickup)} from start</small>
                      </>
                    ) : 'Open slot'}
                  </td>
                  <td>
                    {candidate.current_order ? 'On ' + oid(candidate.current_order) : label(candidate.state)}
                    {candidate.reserved_order && <small>Already reserved {oid(candidate.reserved_order)}</small>}
                  </td>
                </tr>
              )
            })}
          </tbody>
        </table>
      </div>
    </section>
  )
}

function SharedReward({ e, d }) {
  const config = e.rewardConfig
  const terms = [
    ['delivery_time', 'Open-order time', 'per ' + config.time_scale + ' open order-min'],
    ['queue_wait', 'Queued time', 'per ' + config.time_scale + ' waiting order-min, including reserved orders'],
    ['lateness', 'Overdue time', 'per ' + config.time_scale + ' overdue order-min'],
    ['travel', 'Committed travel', 'per ' + config.distance_scale + ' km on the assigned route'],
    ['late_delivery', 'Late delivery', 'per late completion'],
    ['unserved', 'Unserved order', 'per order with no feasible route when the episode ends'],
    ['invalid', 'Invalid assignment', 'per rejected assignment'],
    ['imbalance', 'Workload imbalance', 'at episode end × trip-count standard deviation ÷ max(1, mean trips)'],
  ]
  const normalized = d.reward / e.orders.length
  return (
    <section className="card inset sharedReward" id="agent-reward">
      <h2>{isDual(e.algorithm) ? 'Shared reward function' : 'Dispatch reward function'}</h2>
      <p>
        Sum the signed changes in the ledger from simulation time {clock(d.time)} to {clock(d.rewardEnd)}.
        This window can include activity on other orders. During PPO training the total is divided by the number of orders offered.
      </p>
      <div className="rewardNumbers">
        <div><span>Recorded reward</span><strong>{amount(d.reward, 5)}</strong></div>
        {learned.includes(e.algorithm) && (
          <div><span>Training reward · ÷ {e.orders.length} orders</span><strong>{amount(normalized, 6)}</strong></div>
        )}
      </div>
      {isDual(e.algorithm) && (
        <div className="rewardActors">
          <div className="purple">
            <b>Agent 1 · Order selection</b>
            <p>The order choice changes how long orders wait and which deliveries are likely to run late.</p>
            <strong>Shared training reward {amount(normalized, 6)}</strong>
          </div>
          <div className="teal">
            <b>Agent 2 · Rider assignment</b>
            <p>The rider choice changes travel, pickup and delivery times, and how trips are spread across riders.</p>
            <strong>Shared training reward {amount(normalized, 6)}</strong>
          </div>
        </div>
      )}
      <div className="tableWrap">
        <table>
          <thead>
            <tr><th>Penalty term</th><th>How it is charged</th><th>This decision</th></tr>
          </thead>
          <tbody>
            {terms.map(([key, name, unit]) => (
              <tr key={key}>
                <th scope="row">{name}</th>
                <td>−{config[key]} {unit}</td>
                <td>{amount(d.components[key] ?? 0, 5)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}

export default function AgentWalkthrough({ e, s, jump, peek, back }) {
  const d = s.d
  if (!d) return <Empty e={e} />
  const dual = isDual(e.algorithm)
  const dispatchedOrders = e.decisions
    .map((decision, index) => ({ id: decision.order, index }))
    .sort((a, b) => a.id.localeCompare(b.id))
  const order = d.orders.find((candidate) => candidate.id === d.order)
  const rider = d.riders.find((candidate) => candidate.id === d.rider)
  return (
    <div className="agentWalkthrough">
      <div className="pageTitle">
        <div>
          <h1>Agent walkthrough</h1>
          <p>{label(e.algorithm)} · Decision {s.index + 1} · Simulation time {clock(d.time)}</p>
        </div>
        <div className="row controls">
          <button onClick={back}><ArrowLeft size={16} /> Simulation</button>
          <Pager {...{ e, s, jump }} />
        </div>
      </div>
      <div className="card inset agentHandoff">
        <div className="agentHandoffMain">
          <div>
            <span>{dual ? 'Agent 1 selected' : 'Selected order'}</span>
            <strong>{oid(d.order)} {dual && <small>{pct(order.probability, 4)}</small>}</strong>
          </div>
          <ArrowRight size={19} aria-hidden="true" />
          <div>
            <span>{dual ? 'Agent 2 assigned' : 'Assigned rider'}</span>
            <strong>{rid(d.rider)} {dual && <small>{pct(rider.probability, 4)}</small>}</strong>
          </div>
          <ArrowRight size={19} aria-hidden="true" />
          <div>
            <span>Recorded reward</span>
            <strong>{amount(d.reward, 5)}</strong>
          </div>
        </div>
        <Field label="Jump to order">
          <select value={s.index} onChange={(event) => jump(Number(event.target.value))}>
            {dispatchedOrders.map(({ id, index }) => (
              <option key={id} value={index}>{oid(id)} · Decision {index + 1}</option>
            ))}
          </select>
        </Field>
      </div>
      {dual ? (
        <p className="agentExplanation">
          Agent 1 ranks waiting orders with a feasible rider using waiting time, food readiness, deadline and route estimates.
          Agent 2 ranks riders for that selected order using pickup and delivery estimates, availability and workload.
          Each actor selects its highest-probability eligible candidate in replay. Click a candidate to see its recorded inputs.
        </p>
      ) : (
        <p className="agentExplanation">
          {e.algorithm === 'single'
            ? 'This run scores order and rider pairs with a single PPO policy.'
            : 'This run uses a scheduling rule. Choose Hierarchical PPO in Simulation settings to inspect both actors.'}
        </p>
      )}
      <div className="grid even agentRankings">
        <Ranking key={'orders' + s.index} {...{ e, d, peek }} order />
        <Ranking key={'riders' + s.index} {...{ e, d, peek }} />
      </div>
      <ReservationSummary d={d} />
      <RiderQueue {...{ e, d }} index={s.index} />
      {e.rewardConfig && <SharedReward {...{ e, d }} />}
    </div>
  )
}
