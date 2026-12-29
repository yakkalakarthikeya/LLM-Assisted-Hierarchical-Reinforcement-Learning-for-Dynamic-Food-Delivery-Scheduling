import React, { useState } from 'react'
import { ArrowRight, ArrowLeft, Check, Bike, Store, MapPin } from 'lucide-react'
import { Modal } from './ui'
import { amount, clock, oid, rid, pct, num } from './model'

function Winners({ ranked, order }) {
  const format = order ? oid : rid
  const [first, second] = ranked
  return (
    <>
      <div className="race">
        {ranked.slice(0, 3).map((x, i) => (
          <div key={x.id}>
            <div className="row split">
              <strong>
                {i + 1}. {format(x.id)} {i === 0 && <Check size={14} />}
              </strong>
              <strong>{pct(x.probability, 5)}</strong>
            </div>
            <div className="shareTrack">
              <i style={{ width: 100 * x.probability + '%' }} />
            </div>
            <span>
              {order
                ? amount(x.remaining) +
                  ' min prep left · ' +
                  x.feasible_riders +
                  ' eligible rider' +
                  (x.feasible_riders === 1 ? '' : 's')
                : amount(x.pickup_km, 2) +
                  ' km to pickup · ' +
                  amount(x.wait) +
                  ' min wait · ' +
                  amount(x.eta) +
                  ' min to deliver'}
            </span>
          </div>
        ))}
      </div>
      <p>
        {second
          ? format(first.id) +
            ' leads ' +
            format(second.id) +
            ' by ' +
            amount((first.probability - second.probability) * 100, 5) +
            ' percentage points.'
          : 'Only one eligible option remains.'}{' '}
        The model chooses the highest probability even when the difference is small.
      </p>
    </>
  )
}

export default function Walkthrough({ e, s, close, inspect }) {
  const [step, next] = useState(0)
  const d = s.d
  const eligible = (rows) => rows.filter((x) => x.feasible).sort((a, b) => b.probability - a.probability)
  const orders = eligible(d.orders),
    riders = eligible(d.riders)
  const chosen = d.orders.find((o) => o.id === d.order)
  const masked = d.orders.filter((x) => !x.feasible)
  const titles = ['Check the queue', 'Select one order', 'Check the riders', 'Assign a rider']
  const order = step < 2
  return (
    <Modal title={'Decision ' + (s.index + 1) + ' · ' + clock(d.time)} close={close} wide>
      <div className={'walk ' + (order ? 'purple' : 'teal')}>
        <div className="progress">
          {titles.map((title, i) => (
            <button
              key={title}
              onClick={() => next(i)}
              className={step === i ? 'current' : ''}
              aria-label={title}
            >
              {i + 1}
            </button>
          ))}
        </div>
        <div className="row">
          <span className="tag">Agent {order ? 1 : 2}</span>
          <h2>{titles[step]}</h2>
        </div>
        {step === 0 && (
          <>
            <p>
              {d.orders.length} orders are waiting. An order stays in the running if at least one available
              rider can pick it up and deliver it within the allowed time.
            </p>
            <div className="ordersGrid">
              {d.orders.map((o) => (
                <span key={o.id} className={'cell ' + (o.feasible ? '' : 'excluded')}>
                  {num(o.id)}
                </span>
              ))}
            </div>
            <p>
              <strong>
                {orders.length} eligible · {masked.length} masked.
              </strong>{' '}
              {masked.length
                ? 'Striped orders have no eligible rider. Their probability is zero for this decision.'
                : 'Every order has an eligible rider.'}
            </p>
          </>
        )}
        {step === 1 && (
          <>
            <p>
              Agent 1 uses waiting time, deadlines, preparation, rider availability and{' '}
              {e.algorithm === 'numeric' ? 'other numerical inputs' : 'operational context'}. A neural
              network scores the queue. Masked softmax converts the eligible scores into probabilities that
              sum to 100%.
            </p>
            <h3>
              Top {Math.min(3, orders.length)} of {orders.length} eligible orders
            </h3>
            <Winners ranked={orders} order />
          </>
        )}
        {step === 2 && (
          <>
            <p>
              Order {oid(d.order)} is due at {clock(chosen.deadline)}. The simulator checks each rider’s
              road route and food readiness. The latest permitted finish is{' '}
              {clock(chosen.deadline + e.allowance)}.
            </p>
            <div className="pairs walkList">
              {d.riders.map((r) => (
                <div key={r.id}>
                  <b className="row">
                    <Bike size={17} />
                    {rid(r.id)}
                  </b>
                  <span>
                    {r.available
                      ? 'Finish ' + clock(d.time + r.eta)
                      : 'Free in ' + amount(r.available_in) + ' min'}
                  </span>
                  <strong>{r.reason || 'Eligible'}</strong>
                </div>
              ))}
            </div>
            <p>
              Agent 2 can choose from {riders.length} of {d.riders.length} riders.
            </p>
          </>
        )}
        {step === 3 && (
          <>
            <p>
              Agent 2 scores riders for {oid(d.order)} using travel, pickup wait, workload and the order’s
              features. A shorter pickup distance alone does not determine the winner.
            </p>
            <Winners ranked={riders} />
            <div className="detailBanner">
              <b className="row">
                <Bike size={18} />
                {rid(d.rider)}
              </b>
              <ArrowRight size={15} />
              <b className="row">
                <Store size={17} />
                {chosen.restaurant}
              </b>
              <ArrowRight size={15} />
              <b className="row">
                <MapPin size={17} />
                {oid(d.order)}
              </b>
            </div>
            <p>
              {amount(d.distance, 2)} km total · Estimated finish {clock(d.finish)} · Due{' '}
              {clock(chosen.deadline)}
            </p>
          </>
        )}
        <div className="row split">
          <button onClick={() => next(step - 1)} disabled={!step}>
            <ArrowLeft size={15} />
            Back
          </button>
          <button className="primary" onClick={() => (step === 3 ? inspect('both') : next(step + 1))}>
            {step === 3 ? 'See full decision' : titles[step + 1]}
            <ArrowRight size={15} />
          </button>
        </div>
      </div>
    </Modal>
  )
}
