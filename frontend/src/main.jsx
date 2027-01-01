import React, { useState, useEffect, useRef } from 'react'
import { createRoot } from 'react-dom/client'
import {
  ArrowRight,
  Bike,
  CheckCircle2,
  CircleHelp,
  Clock3,
  FlaskConical,
  Map,
  Package,
  Pause,
  Play,
  RotateCcw,
  Search,
  SkipForward,
  SlidersHorizontal,
  Timer,
  ChartNoAxesCombined,
  Workflow,
  LoaderCircle,
  ListTree,
} from 'lucide-react'
import '@fontsource-variable/inter'
import './style.css'
import './workspace.css'
import {
  amount,
  label,
  oid,
  rid,
  clock,
  duration,
  api,
  advance,
  snapshot,
  settingsDefault,
  preferred,
  learned,
} from './model'
import { AgentPanel, Detail, IconButton, Field, Select, Modal } from './ui'
import CityMap from './CityMap'
import Decisions from './Decisions'
import AgentWalkthrough from './AgentWalkthrough'
import Walkthrough from './Walkthrough'
import { Training, Research } from './Lab'

const pages = [
  ['Simulation', Map],
  ['Decision explorer', Workflow],
  ['Training lab', FlaskConical],
  ['Research', ChartNoAxesCombined],
  ['Agents', ListTree],
]
function Header({ page, go, help, online }) {
  return (
    <header>
      <div className="shell nav">
        <button className="brand" onClick={() => go(0)}>
          <svg width="34" height="34" viewBox="0 0 36 36" fill="none" aria-hidden="true">
            <rect width="36" height="36" rx="10" fill="#f45727" />
            <path
              d="M7.5 17.4 28 8l-8.8 20-3.3-8-8.4-2.6Z"
              stroke="white"
              strokeWidth="2.3"
              strokeLinejoin="round"
            />
            <path d="M16 20 27 9" stroke="white" strokeWidth="2.2" />
          </svg>
          Dispatch Lab
        </button>
        <nav>
          {pages.map(([name, Icon], i) => (
            <button key={name} className={page === i ? 'active' : ''} aria-current={page === i ? 'page' : undefined} onClick={() => go(i)}>
              <Icon size={17} />
              {name}
            </button>
          ))}
        </nav>
        <div className="row system">
          <span>
            <i className={online ? '' : 'off'} />
            {online ? 'Engine online' : 'Connecting'}
          </span>
          <IconButton title="How it works" icon={CircleHelp} onClick={help} />
        </div>
      </div>
    </header>
  )
}
function Configure({ cat, options, run, close }) {
  const [x, set] = useState(options)
  const update = (key, val) => set({ ...x, [key]: val })
  return (
    <Modal title="Simulation settings" close={close}>
      <form
        onSubmit={(ev) => {
          ev.preventDefault()
          run(x)
        }}
      >
        <Field label="Scenario">
          <select
            value={x.scenario}
            onChange={(ev) => {
              const scenario = ev.target.value,
                { orders, riders } = cat.scenarios[scenario]
              set({ ...x, scenario, orders, riders })
            }}
          >
            {Object.keys(cat.scenarios).map((k) => (
              <option key={k} value={k}>
                {k === 'batch' ? 'Simultaneous batch' : label(k)}
              </option>
            ))}
          </select>
        </Field>
        <p>
          {x.scenario === 'batch'
            ? 'All orders arrive at once. Delivery targets are 18–40 minutes. Orders stay open past their deadline.'
            : 'Orders arrive over time. The policy only sees waiting orders.'}
        </p>
        <div className="formGrid">
          {[
            ['orders', 1, 120],
            ['riders', 1, 16],
            ['seed', 0, 2147483647],
          ].map(([key, min, max]) => (
            <Field label={label(key)} key={key}>
              <input
                required
                type="number"
                min={min}
                max={max}
                value={x[key]}
                onChange={(ev) => update(key, ev.target.value)}
              />
            </Field>
          ))}
        </div>
        <Field label="Scheduler">
          <Select
            items={cat.modes}
            value={x.algorithm}
            onChange={(ev) =>
              set({ ...x, algorithm: ev.target.value, checkpoint: preferred(cat.models, ev.target.value) })
            }
          />
        </Field>
        {learned.includes(x.algorithm) && (
          <Field label="Model checkpoint">
            <select value={x.checkpoint} required onChange={(ev) => update('checkpoint', ev.target.value)}>
              <option value="">Select a trained model</option>
              {cat.models
                .filter((m) => m.mode === x.algorithm)
                .map((m) => (
                  <option key={m.name} value={m.name}>
                    {m.name} · {m.steps} steps
                  </option>
                ))}
            </select>
          </Field>
        )}
        <div className="row end">
          <button type="button" onClick={close}>
            Cancel
          </button>
          <button className="primary">Load simulation</button>
        </div>
      </form>
    </Modal>
  )
}
function Metrics({ s, e }) {
  const idle = s.riders.filter((r) => r.state === 'available' && !r.reserved).length
  const rows = [
    [Clock3, 'Simulation time', clock(s.time), 'slate'],
    [Package, 'Waiting · reserved', s.pending + ' · ' + s.reserved, 'purple'],
    [Bike, 'Available riders', idle + ' / ' + s.riders.length, 'teal'],
    [CheckCircle2, 'Delivered', s.delivered.length + ' / ' + e.orders.length, 'blue'],
    [
      Timer,
      'On time / offered',
      Math.round((100 * (s.delivered.length - s.late)) / e.orders.length) + '%',
      'amber',
    ],
  ]
  return (
    <section className="metrics card">
      {rows.map(([I, key, v, theme]) => (
        <div key={key}>
          <span className={'kpiIcon ' + theme}>
            <I size={21} />
          </span>
          <div>
            <span>{key}</span>
            <strong>{v}</strong>
          </div>
        </div>
      ))}
    </section>
  )
}
function Records({ s, e, setFocus, viewDecision }) {
  const [tab, set] = useState('Orders'),
    [search, find] = useState(''),
    [filter, select] = useState('all')
  const hits = (text) => text.toLowerCase().includes(search.toLowerCase())
  const rows = s.orders.filter(
    (o) =>
      hits(oid(o.id) + ' ' + o.restaurant + ' ' + (o.d ? rid(o.d.rider) : '')) &&
      (filter === 'all' || filter === o.state),
  )
  return (
    <section className="card records">
      <div className="cardHead">
        <div className="tabs row">
          {['Orders', 'Riders', 'Events'].map((k) => (
            <button className={tab === k ? 'active' : ''} key={k} onClick={() => set(k)}>
              {k} <small>{s[k.toLowerCase()].length}</small>
            </button>
          ))}
        </div>
        {tab === 'Orders' && (
          <div className="row push">
            <label className="search">
              <Search size={15} />
              <input
                aria-label="Search orders"
                placeholder="Search orders"
                value={search}
                onChange={(ev) => find(ev.target.value)}
              />
            </label>
            <select aria-label="Order status" value={filter} onChange={(ev) => select(ev.target.value)}>
              <option value="all">All statuses</option>
              {['pending', 'reserved', 'assigned', 'waiting', 'picked_up', 'completed', 'unserved'].map((k) => (
                <option key={k} value={k}>
                  {label(k)}
                </option>
              ))}
            </select>
          </div>
        )}
      </div>
      <div className="tableWrap">
        {tab === 'Orders' ? (
          <table>
            <thead>
              <tr>
                {['Order', 'Restaurant', 'Status', 'Age', 'Deadline (sim.)', 'Rider', 'Pickup (sim.)', 'Delivery (sim.)', 'Decision'].map(
                  (k) => (
                    <th key={k}>{k}</th>
                  ),
                )}
              </tr>
            </thead>
            <tbody>
              {rows.map((o) => (
                <tr key={o.id}>
                  <td>
                    <button
                      className="link"
                      onClick={() => {
                        setFocus(o.id)
                        window.scrollTo({ top: 0, behavior: 'smooth' })
                      }}
                    >
                      {oid(o.id)}
                    </button>
                  </td>
                  <td>{o.restaurant}</td>
                  <td>
                    <span className={'badge ' + (o.state === 'completed' && o.completed > o.deadline ? 'late' : o.state)}>
                      {o.state === 'completed' && o.completed > o.deadline
                        ? 'Delivered late'
                        : o.state === 'pending' && s.time > o.deadline
                          ? 'Waiting past deadline'
                          : label(o.state)}
                    </span>
                    {o.state === 'unserved' && ' · ' + label(o.reason)}
                  </td>
                  <td>
                    {duration(
                      (o.state === 'completed'
                        ? o.completed
                        : o.state === 'unserved'
                          ? o.unserved
                          : s.time) - o.arrival,
                    )}
                  </td>
                  <td>{clock(o.deadline)}</td>
                  <td>{o.d ? rid(o.d.rider) : '—'}</td>
                  <td>{o.d ? clock(o.d.route.pickup) : '—'}</td>
                  <td>
                    {o.d ? clock(o.d.finish) : '—'}
                    {o.d?.finish > o.deadline && <small className="lateText"> +{amount(o.d.finish - o.deadline)}m</small>}
                  </td>
                  <td>
                    {o.d ? (
                      <button className="link" onClick={() => viewDecision(e.decisions.indexOf(o.d))}>
                        Inspect <ArrowRight size={13} />
                      </button>
                    ) : (
                      '—'
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : tab === 'Riders' ? (
          <table className="riderRecords">
            <thead>
              <tr>
                <th>Rider</th>
                <th>State</th>
                <th>Current order</th>
                <th>Reserved next</th>
                <th className="riderExtra">Trips assigned</th>
                <th className="riderExtra">Position</th>
              </tr>
            </thead>
            <tbody>
              {s.riders.map((r) => (
                <tr key={r.id}>
                  <td>{rid(r.id)}</td>
                  <td>{label(r.state)}</td>
                  <td>{r.active ? oid(r.active.order) : '—'}</td>
                  <td>{r.reserved ? <>{oid(r.reserved.order)}<br /><small>Starts {clock(r.reserved.route.departure)}</small></> : '—'}</td>
                  <td className="riderExtra">{r.trips}</td>
                  <td className="riderExtra">{r.point.map((x) => amount(x, 5)).join(', ')}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : (
          <table>
            <thead>
              <tr>
                <th>Time</th>
                <th>Event</th>
                <th>Details</th>
              </tr>
            </thead>
            <tbody>
              {s.events.map(([t, k, id], i) => (
                <tr key={i}>
                  <td>{clock(t)}</td>
                  <td>{label(k)}</td>
                  <td>{id.replace(/O\d+/g, oid).replace(/V\d+/g, rid)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        {tab === 'Orders' && !rows.length && <p>No orders match.</p>}
      </div>
      {tab === 'Orders' && (
        <div className="recordFoot">
          {s.orders.length} of {e.orders.length} arrived · {s.late} delivered late
          {s.unserved > 0 && ' · ' + s.unserved + ' unserved'} · Mean delivery time{' '}
          {s.delivered.length
            ? amount(s.delivered.reduce((a, o) => a + o.completed - o.arrival, 0) / s.delivered.length) +
              ' min'
            : '—'}
        </div>
      )}
    </section>
  )
}
const position = (e, index = 0) => ({
  index: e.decisions.length ? index : -1,
  time: e.decisions[index]?.time ?? 0,
  hold: 2,
})
function App() {
  const [page, pageTo] = useState(0),
    [initial, begin] = useState('both'),
    [modal, show] = useState(null)
  const [cat, catalog] = useState(null),
    [geo, map] = useState(null),
    [e, save] = useState(null),
    [settings, config] = useState(settingsDefault)
  const [pos, move] = useState({ index: 0, time: 0, hold: 2 }),
    [playing, play] = useState(false),
    [speed, rate] = useState(1)
  const [focus, setFocus] = useState(null),
    [error, warn] = useState(''),
    [busy, loading] = useState(true)
  const [job, track] = useState({}),
    last = useRef(null)
  const [compact, choosePanel] = useState('decisions')
  const refresh = () =>
    api('catalog').then((c) => {
      catalog(c)
      return c
    })
  async function run(opts) {
    play(false)
    show(null)
    warn('')
    loading(true)
    try {
      const result = await api('episode', opts)
      save(result)
      config(opts)
      move(position(result))
      setFocus(null)
      pageTo(0)
      window.scrollTo(0, 0)
    } catch (err) {
      warn(err.message)
    } finally {
      loading(false)
    }
  }
  async function init() {
    warn('')
    loading(true)
    try {
      const [c, g] = await Promise.all([refresh(), api('map')])
      map(g)
      const checkpoint = preferred(c.models, 'hierarchical')
      await run({ ...settingsDefault, algorithm: checkpoint ? 'hierarchical' : 'matching', checkpoint })
    } catch (err) {
      warn(err.message)
      loading(false)
    }
  }
  useEffect(() => {
    init()
  }, [])
  useEffect(() => {
    let alive = true
    const poll = async () => {
      try {
        const j = await api('job')
        if (!alive) return
        const id = (j.name || '') + '-' + (j.status || '')
        if (last.current !== null && last.current !== id) await refresh()
        last.current = id
        track(j)
      } catch (err) {
        if (alive) warn(err.message)
      }
    }
    poll()
    const timer = setInterval(poll, 2500)
    return () => {
      alive = false
      clearInterval(timer)
    }
  }, [])
  const done = !!e && pos.time >= e.duration && pos.index === e.decisions.length - 1
  useEffect(() => {
    if (!playing || !e) return
    if (done) {
      play(false)
      return
    }
    let previous = performance.now()
    const timer = setInterval(() => {
      const now = performance.now(),
        delta = Math.min(0.2, (now - previous) / 1000) * speed
      previous = now
      move((p) => advance(e, p, delta))
    }, 60)
    return () => clearInterval(timer)
  }, [playing, e, speed, done])
  function go(i, tab = 'both') {
    play(false)
    show(null)
    pageTo(i)
    begin(tab)
    window.scrollTo(0, 0)
  }
  function jump(i) {
    play(false)
    setFocus(null)
    move(position(e, i))
  }
  function open(m) {
    play(false)
    show(m)
  }
  function close() {
    show(null)
  }
  const inspect = (tab) => go(1, tab)
  const peek = (type, data) => open({ type, data })
  const s = e && snapshot(e, pos.index, pos.time)
  const lab = {
    cat,
    refresh,
    job,
    track,
    load: (checkpoint) => run({ ...settings, checkpoint: checkpoint.name, algorithm: checkpoint.mode }),
    evaluate: (m) => {
      go(3)
      begin(m)
    },
  }
  return (
    <>
      <Header page={page} go={go} online={!!cat} help={() => open('help')} />
      <main className="shell">
        {error && (
          <div className="alert row split">
            {error}
            <button onClick={() => (e ? warn('') : init())}>{e ? 'Dismiss' : 'Retry'}</button>
          </div>
        )}
        {busy && (
          <div className="loading">
            <LoaderCircle size={30} />
            <h2>Preparing simulation</h2>
            <p>Loading city routes and computing dispatch decisions…</p>
          </div>
        )}
        {!busy && page === 0 && e && (
          <>
            <div className="pageTitle">
              <div>
                <div className="row">
                  <h1>Live simulation</h1>
                  <span className={'status ' + (playing ? 'running' : '')}>
                    <i />
                    {done ? 'Complete' : playing ? 'Playing' : 'Paused'}
                  </span>
                </div>
                <div className="subtitle">
                  {e.scenario === 'batch' ? e.orders.length + '-order batch' : label(e.scenario)}
                  <i />
                  {label(e.algorithm)}
                  <i />
                  {label(s.d?.context?.parsed?.source || e.mode)}
                  <i />
                  Seed {e.seed}
                </div>
              </div>
              <div className="row controls">
                <button onClick={() => open('config')}>
                  <SlidersHorizontal size={16} />
                  Configure
                </button>
                <span className="separator" />
                <IconButton title="Reset simulation" icon={RotateCcw} onClick={() => jump(0)} />
                <select
                  aria-label="Simulation speed"
                  title="Playback speed in simulated minutes per second"
                  value={speed}
                  onChange={(ev) => rate(+ev.target.value)}
                >
                  {[0.5, 1, 2, 4, 8].map((n) => (
                    <option value={n} key={n}>
                      {n}×
                    </option>
                  ))}
                </select>
                <IconButton
                  title="Step to next decision"
                  icon={SkipForward}
                  onClick={() => {
                    if (s.index < e.decisions.length - 1) jump(s.index + 1)
                    else {
                      play(false)
                      move({ ...pos, time: e.duration })
                    }
                  }}
                  disabled={done}
                />
                <button
                  className="primary"
                  onClick={() => {
                    if (done) jump(0)
                    setFocus(null)
                    play(!playing)
                  }}
                >
                  {playing ? (
                    <Pause size={16} fill="currentColor" />
                  ) : (
                    <Play size={15} fill="currentColor" />
                  )}
                  {done ? 'Replay' : playing ? 'Pause' : 'Play'}
                </button>
              </div>
            </div>
            <Metrics {...{ s, e }} />
            <div className="chips compact">
              <button
                className={compact === 'decisions' ? 'on' : ''}
                onClick={() => choosePanel('decisions')}
              >
                Decisions
              </button>
              <button className={compact === 'map' ? 'on' : ''} onClick={() => choosePanel('map')}>
                Delivery map
              </button>
            </div>
            <div className={'grid overview show-' + compact}>
              <CityMap {...{ geo, e, s, focus, setFocus }} />
              <AgentPanel {...{ e, s, jump, inspect, peek }} walk={() => open('walk')} openAgents={() => go(4)} />
            </div>
            <Records
              {...{ e, s }}
              setFocus={(id) => {
                setFocus(id)
                choosePanel('map')
              }}
              viewDecision={(i) => {
                jump(i)
                inspect('both')
              }}
            />
          </>
        )}
        {!busy && page === 1 && e && <Decisions {...{ e, s, jump, peek, initial }} back={() => go(0)} />}
        {!busy && page === 2 && cat && <Training {...lab} />}
        {!busy && page === 3 && cat && (
          <Research {...lab} preset={typeof initial === 'object' ? initial : null} />
        )}
        {!busy && page === 4 && e && <AgentWalkthrough {...{ e, s, jump, peek }} back={() => go(0)} />}
      </main>
      {modal === 'config' && <Configure cat={cat} options={settings} run={run} close={close} />}
      {modal === 'walk' && <Walkthrough {...{ e, s, close, inspect }} />}
      {modal?.data && <Detail item={modal} {...{ e, s, close }} />}
      {modal === 'help' && (
        <Modal title="How dispatch works" close={close}>
          <h3>1. Start with the queue</h3>
          <p>
            The default example sends 50 orders at once through the Hyderabad simulator. The purple grid
            shows the queue just before each assignment. The map and totals include that assignment.
          </p>
          <h3>2. Read the agents</h3>
          <p>
            For hierarchical PPO, the first actor picks an order. The second picks a rider for it. Grey
            cells cannot be chosen. Click a cell to see its inputs or open Decision explorer for exact
            probabilities.
          </p>
          <h3>3. Step through time</h3>
          <p>
            Use the arrows to move one dispatch at a time. Multiple decisions can happen at the same minute.
            Play follows a computed episode on real road geometry with simulated traffic. Simulation time
            is elapsed from the beginning of the run. Pickup countdowns identify their starting point.
          </p>
          <p>
            Riders are labelled R01, R02 and so on. Mock context uses keywords. The included checkpoints are
            short training runs.
          </p>
          {e && <p>Active scheduler · {e.checkpoint || label(e.algorithm)}</p>}
        </Modal>
      )}
    </>
  )
}
createRoot(document.getElementById('root')).render(<App />)
