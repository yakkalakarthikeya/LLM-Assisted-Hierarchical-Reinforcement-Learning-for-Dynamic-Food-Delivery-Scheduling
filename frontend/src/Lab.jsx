import React, { useEffect, useState } from 'react'
import { Play, Download, Copy, Square, ArrowRight, FileText } from 'lucide-react'
import { Field, Select } from './ui'
import { api, amount, label, preferred, learned } from './model'

function useData(url, tick) {
  const [data, set] = useState(null),
    [error, warn] = useState('')
  useEffect(() => {
    if (!url) return
    let live = true
    const get = () =>
      api(url)
        .then((d) => {
          if (live) {
            set({ url, d })
            warn('')
          }
        })
        .catch((e) => {
          if (live) warn(e.message)
        })
    get()
    const timer = tick && setInterval(get, 2500)
    return () => {
      live = false
      clearInterval(timer)
    }
  }, [url, tick])
  return [data?.url === url ? data.d : null, error]
}
const working = (j) => ['Running', 'Stopping'].includes(j.status)
function Job({ job, track }) {
  const [error, warn] = useState('')
  if (!job.name) return null
  return (
    <div className="card job">
      <div className="row split">
        <h3>
          {label(job.kind)} · {job.name} · {job.status}
        </h3>
        {job.kind === 'training' && job.status === 'Running' && (
          <button
            onClick={() =>
              api('job/stop', {})
                .then(track)
                .catch((e) => warn(e.message))
            }
          >
            <Square size={14} />
            Stop safely
          </button>
        )}
      </div>
      {error && <p>{error}</p>}
      <details>
        <summary>Process log</summary>
        <pre>{job.log || 'Starting process…'}</pre>
      </details>
    </div>
  )
}
function Numbers({ state, set, fields, disabled = false }) {
  return (
    <div className="formGrid">
      {fields.map(([k, name, min, max, step = 1]) => (
        <Field key={k} label={name}>
          <input
            required
            disabled={disabled}
            type="number"
            min={min}
            max={max}
            step={step}
            value={state[k]}
            onChange={(ev) => set({ ...state, [k]: ev.target.value })}
          />
        </Field>
      ))}
    </div>
  )
}
function Chart({ rows, metric, x }) {
  const points = rows.filter((r) => r[metric] !== '' && r[metric] != null && Number.isFinite(+r[metric]))
  if (!points.length) return <p>No completed measurements yet.</p>
  const values = points.map((r) => +r[metric]),
    lo = Math.min(...values),
    hi = Math.max(...values)
  const span = hi - lo || 1,
    start = +points[0][x],
    end = +points.at(-1)[x]
  const coords = points.map((r) => [
    end === start ? 300 : 65 + (504 * (r[x] - start)) / (end - start),
    hi === lo ? 95 : 163 - (r[metric] - lo) * 133,
  ])
  return (
    <svg className="chart" viewBox="0 0 600 205" aria-label={label(metric) + ' by ' + x}>
      {(hi === lo ? [0.5] : [0, 0.5, 1]).map((n) => (
        <g key={n}>
          <path d={'M65 ' + (163 - n * 133) + 'h504'} stroke="#e3e5ec" />
          <text x="57" y={167 - n * 133} textAnchor="end">
            {amount(lo + (hi - lo) * n, 3)}
          </text>
        </g>
      ))}
      <polyline
        points={coords.map((p) => p.join(',')).join(' ')}
        fill="none"
        stroke="#735ce5"
        strokeWidth="2.5"
      />
      {coords.map(([a, b], i) => (
        <circle key={i} cx={a} cy={b} r="3.5" fill="#735ce5">
          <title>
            {label(x)} {points[i][x]} · {values[i]}
          </title>
        </circle>
      ))}
      {start !== end && (
        <>
          <text x="65" y="188">
            {start}
          </text>
          <text x="569" y="188" textAnchor="end">
            {end}
          </text>
        </>
      )}
      <text x="315" y="188" textAnchor="middle">
        {label(x)}
        {start === end ? ' ' + start : ''}
      </text>
    </svg>
  )
}
const trainFields = [
  ['seed', 'Training seed', 0, 2147483647],
  ['hidden', 'Width', 8, 256],
  ['rollout', 'Rollout', 2, 4096],
  ['epochs', 'Epochs', 1, 40],
  ['lr', 'Learning rate', 0.000001, 0.1, 0.000001],
]
export function Training({ cat, refresh, job, track, load, evaluate }) {
  const [x, set] = useState({
    mode: 'hierarchical',
    scenario: 'normal',
    steps: 2048,
    device: 'cpu',
    seed: 0,
    hidden: 64,
    rollout: 256,
    epochs: 4,
    lr: 0.0003,
    resume: '',
  })
  const [error, warn] = useState(''),
    [copy, name] = useState(''),
    [model, choose] = useState(preferred(cat.models, 'hierarchical'))
  const [run, show] = useState(cat.logs[0] || ''),
    [metric, plot] = useState('actor_loss')
  const busy = working(job)
  const active = busy && job.kind === 'training'
  const log = active ? job.name : run
  const [data, err] = useData(log ? 'logs/' + log : null, active)
  const m = cat.models.find((i) => i.name === model),
    resume = cat.models.find((i) => i.name === x.resume)
  const last = data?.updates.at(-1)
  const scenario = cat.scenarios[x.scenario]
  async function train(ev) {
    ev.preventDefault()
    warn('')
    try {
      const j = await api('job/training', x)
      track(j)
      show(j.name)
    } catch (e) {
      warn(e.message)
    }
  }
  async function save() {
    try {
      const result = await api('copy', { checkpoint: model, name: copy })
      await refresh()
      choose(result.name)
      name('')
      warn('')
    } catch (e) {
      warn(e.message)
    }
  }
  return (
    <>
      <div className="pageTitle">
        <div>
          <h1>Training lab</h1>
          <p>Train local policies and monitor real PPO updates.</p>
        </div>
      </div>
      <Job {...{ job, track }} />
      {error && <div className="alert">{error}</div>}
      <div className="grid lab">
        <form className="card inset" onSubmit={train}>
          <h2>Training setup</h2>
          <Field label="Starting point">
            <select value={x.resume} onChange={(ev) => set({ ...x, resume: ev.target.value })}>
              <option value="">New model</option>
              {cat.models
                .filter((i) => i.resume)
                .map((i) => (
                  <option key={i.name} value={i.name}>
                    Resume {i.name}
                  </option>
                ))}
            </select>
          </Field>
          {resume ? (
            <p>
              {label(resume.mode)} · {resume.steps} steps · {label(resume.config.simulation.scenario)} ·
              Restoring saved optimizer and settings
            </p>
          ) : (
            <>
              <Field label="Policy">
                <Select
                  items={learned}
                  value={x.mode}
                  onChange={(ev) => set({ ...x, mode: ev.target.value })}
                />
              </Field>
              <Field label="Scenario">
                <Select
                  items={Object.keys(cat.scenarios).filter((s) => s !== 'batch')}
                  value={x.scenario}
                  onChange={(ev) => set({ ...x, scenario: ev.target.value })}
                />
              </Field>
              <p>
                {scenario.orders} orders · {scenario.riders} riders · {scenario.restaurants} restaurants
              </p>
              <details>
                <summary>PPO settings</summary>
                <Numbers state={x} set={set} fields={trainFields} />
              </details>
            </>
          )}
          <div className="half">
            <Field label="Additional steps">
              <input
                type="number"
                min="1"
                max="100000"
                required
                value={x.steps}
                onChange={(ev) => set({ ...x, steps: ev.target.value })}
              />
            </Field>
            <Field label="Device">
              <Select
                items={['cpu', 'auto', 'cuda']}
                value={x.device}
                onChange={(ev) => set({ ...x, device: ev.target.value })}
              />
            </Field>
          </div>
          <button className="primary" disabled={busy}>
            <Play size={15} />
            {resume ? 'Resume training' : 'Start training'}
          </button>
        </form>
        <section className="card inset">
          <h2>Training progress</h2>
          {active ? (
            <p>Following {job.name}</p>
          ) : (
            <Field label="Run">
              <select value={run} onChange={(ev) => show(ev.target.value)}>
                {cat.logs.map((k) => (
                  <option key={k}>{k}</option>
                ))}
              </select>
            </Field>
          )}
          {last ? (
            <>
              <div className="figures">
                {[
                  ['Steps', last.steps],
                  ['Episodes', last.episodes],
                  ['Updates', last.update],
                  ['Mean reward', last.mean_episode_reward ? amount(last.mean_episode_reward, 2) : '—'],
                ].map(([l, v]) => (
                  <div key={l}>
                    {l}
                    <b>{v}</b>
                  </div>
                ))}
              </div>
              <Field label="Plot">
                <Select
                  items={[
                    'actor_loss',
                    'value_loss',
                    'entropy',
                    'reward',
                    'reward_moving_average',
                    'mean_episode_reward',
                    'validation_reward',
                    'approx_kl',
                  ]}
                  value={metric}
                  onChange={(ev) => plot(ev.target.value)}
                />
              </Field>
              {['reward', 'reward_moving_average'].includes(metric) ? (
                <Chart rows={data.episodes} metric={metric} x="episode" />
              ) : (
                <Chart rows={data.updates} metric={metric} x="steps" />
              )}
              <p>
                {last.mode === 'single'
                  ? 'Single actor'
                  : last.update + ' joint updates for the order and rider actors'}{' '}
                · Validation reward{' '}
                {amount(data.updates.filter((r) => r.validation_reward).at(-1)?.validation_reward, 2)}
              </p>
              <details>
                <summary>Recorded updates</summary>
                <div className="tableWrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Steps</th>
                        <th>Policy loss</th>
                        <th>Value loss</th>
                        <th>Entropy</th>
                      </tr>
                    </thead>
                    <tbody>
                      {data.updates
                        .slice()
                        .reverse()
                        .map((r, i) => (
                          <tr key={i}>
                            <td>{r.steps}</td>
                            <td>{amount(r.actor_loss, 5)}</td>
                            <td>{amount(r.value_loss, 4)}</td>
                            <td>{amount(r.entropy, 4)}</td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </div>
              </details>
            </>
          ) : (
            <p>{active ? 'Waiting for the first update…' : err || 'No updates recorded yet.'}</p>
          )}
        </section>
      </div>
      <section className="card inset">
        <h2>Checkpoint library</h2>
        <Field label="Saved model">
          <select value={model} onChange={(ev) => choose(ev.target.value)}>
            {cat.models.map((i) => (
              <option key={i.name}>{i.name}</option>
            ))}
          </select>
        </Field>
        {m && (
          <>
            <p>
              {label(m.mode)} · {m.steps} steps · {m.resume ? 'Optimizer saved' : 'Inference only'} ·
              Training seed {m.seed}
            </p>
            <div className="row controls">
              <button onClick={() => load(m)}>Load in simulation</button>
              <button onClick={() => evaluate(m)}>
                Evaluate <ArrowRight size={15} />
              </button>
              <input
                aria-label="Copy name"
                placeholder="Copy name"
                value={copy}
                onChange={(ev) => name(ev.target.value)}
              />
              <button disabled={!copy} onClick={save}>
                <Copy size={15} />
                Save copy
              </button>
            </div>
          </>
        )}
      </section>
    </>
  )
}
const researchFields = [
  ['orders', 'Orders', 1, 500],
  ['riders', 'Riders', 1, 100],
  ['restaurants', 'Restaurants', 1, 100],
  ['traffic', 'Traffic factor', 0.1, 5, 0.1],
  ['delay', 'Prep delay', 0, 120, 0.1],
  ['min', 'Min deadline', 1, 180, 0.1],
  ['max', 'Max deadline', 1, 180, 0.1],
]
function Checks({ items, values, set }) {
  return (
    <div className="checks">
      {items.map((k) => (
        <label key={k}>
          <input
            type="checkbox"
            checked={values.includes(k)}
            onChange={() => set(values.includes(k) ? values.filter((i) => i !== k) : [...values, k])}
          />
          {label(k)}
        </label>
      ))}
    </div>
  )
}
function Report({ name }) {
  const [data, error] = useData('results/' + name, false)
  const [scenario, choose] = useState(''),
    [metric, set] = useState('')
  if (!data) return <p>{error || 'Loading results…'}</p>
  const study = data.meta.protocol
  const cases = study ? ['overall', ...Object.keys(data.meta.scenarios)] : Object.keys(data.meta.scenarios)
  const current = cases.includes(scenario)
    ? scenario
    : study
      ? 'overall'
      : cases.includes('normal')
        ? 'normal'
        : cases[0]
  const selectedMetric = metric || study?.primary || 'average_delivery_minutes'
  const metrics = [...new Set(data.summary.map((r) => r.metric))]
  const rows = data.summary
    .filter((r) => r.scenario === current && r.metric === selectedMetric)
    .sort((a, b) => b.mean - a.mean)
  const extent = Math.max(...rows.map((r) => Math.abs(r.mean)), 0.000001)
  const note = study
    ? data.meta.training_seeds.length +
      ' training seeds · ' +
      data.meta.seeds.length +
      ' held-out seeds · ' +
      (data.meta.llm?.model || 'Keyword and numerical context') +
      ' · Simulated traffic'
    : 'Matched seeds ' +
      data.meta.seeds.join(', ') +
      ' · ' +
      label(data.meta.scenarios[current].llm.mode) +
      ' · Simulated traffic'
  const text = [
    '# Dispatch Lab · ' + label(current),
    note,
    '## ' + label(selectedMetric),
    '|Scheduler|Mean|SD|95% interval|',
    '|---|---:|---:|---:|',
    ...rows.map(
      (r) => '|' + [label(r.algorithm), r.mean, r.std, r.ci95_low + ' to ' + r.ci95_high].join('|') + '|',
    ),
    '',
    'Small seed counts limit conclusions.',
  ].join('\n')
  return (
    <>
      {!data.meta.reservations && <p>Archived results from the previous dispatch rules.</p>}
      {study && (
        <details open>
          <summary>Success criteria and results</summary>
          <p>
            The primary metric counts on-time deliveries as a share of all orders. A comparison passes when
            the 95% interval clears the minimum gain, the adjusted p-value is below 0.05, and applicable
            guardrails pass.
          </p>
          <div className="tableWrap">
            <table>
              <thead>
                <tr>
                  <th>Comparison</th>
                  <th>Gain (pp)</th>
                  <th>95% interval</th>
                  <th>Minimum</th>
                  <th>Adjusted p</th>
                  <th>Result</th>
                </tr>
              </thead>
              <tbody>
                {data.meta.comparisons.map((c) => (
                  <tr key={c.comparison}>
                    <td>
                      {label(c.candidate)} vs {label(c.baseline)}
                    </td>
                    <td>{amount(c.gain_pp, 2)}</td>
                    <td>
                      {amount(c.low_pp, 2)} to {amount(c.high_pp, 2)}
                    </td>
                    <td>{amount(c.margin_pp, 1)} pp</td>
                    <td>{amount(c.p_holm, 5)}</td>
                    <td>
                      <span className={c.passed ? 'badge completed' : ''}>
                        {c.passed ? 'Met' : 'Below criteria'}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p>
            The paired p-values are conditional on the trained checkpoints. The intervals include
            training-seed variation.
          </p>
          <details>
            <summary>Service guardrails versus rolling matching</summary>
            <div className="tableWrap">
              <table>
                <thead>
                  <tr>
                    <th>Policy</th>
                    <th>Metric</th>
                    <th>Tested value</th>
                    <th>Limit</th>
                    <th>Result</th>
                  </tr>
                </thead>
                <tbody>
                  {data.meta.guardrails.map((g) => (
                    <tr key={g.candidate + g.metric}>
                      <td>{label(g.candidate)}</td>
                      <td>
                        {label(g.metric)}
                        {g.baseline ? ' increase' : ''}
                      </td>
                      <td>{amount(g.scored, 3)}</td>
                      <td>{amount(g.limit, 3)}</td>
                      <td>{g.passed ? 'Met' : 'Exceeded'}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </details>
        </details>
      )}
      <div className="half">
        <Field label="Test scenario">
          <Select items={cases} value={current} onChange={(ev) => choose(ev.target.value)} />
        </Field>
        <Field label="Metric">
          <Select items={metrics} value={selectedMetric} onChange={(ev) => set(ev.target.value)} />
        </Field>
      </div>
      <p>{note}</p>
      {selectedMetric === 'llm_cost_estimate' &&
      !data.summary.some((r) => r.metric === 'llm_cost_configured' && +r.mean > 0) ? (
        <p>API prices were not configured for this run.</p>
      ) : (
        <div className="tableWrap">
          <table className="result">
            <thead>
              <tr>
                <th>Scheduler</th>
                <th>Mean</th>
                <th>SD</th>
                <th>95% interval</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.algorithm}>
                  <td>{label(r.algorithm)}</td>
                  <td>
                    <div className="row barCell">
                      <span className="bar">
                        <i style={{ width: (100 * Math.abs(r.mean)) / extent + '%' }} />
                      </span>
                      {amount(r.mean, 3)}
                    </div>
                  </td>
                  <td>{amount(r.std, 2)}</td>
                  <td>
                    {amount(r.ci95_low, 2)} – {amount(r.ci95_high, 2)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <p>
        {study
          ? 'Intervals resample training and held-out seeds. Scenario results describe this simulator.'
          : 'Intervals use seed-level means. Small samples limit conclusions.'}{' '}
        Bar length shows absolute magnitude.
      </p>
      <div className="row controls">
        {(study ? ['summary', 'episodes', 'paired_tests', 'guardrails'] : ['summary', 'episodes']).map(
          (f) => (
            <a className="button" href={'/api/results/' + name + '/' + f + '.csv'} key={f}>
              <Download size={14} />
              {label(f)} CSV
            </a>
          ),
        )}
        <a
          className="button"
          download="report.md"
          href={
            study
              ? '/api/results/' + name + '/report.md'
              : 'data:text/markdown;charset=utf-8,' + encodeURIComponent(text)
          }
        >
          <FileText size={14} />
          Report
        </a>
      </div>
    </>
  )
}
export function Research({ cat, job, track, preset }) {
  const models = Object.fromEntries(learned.map((m) => [m, preferred(cat.models, m)]))
  if (preset) models[preset.mode] = preset.name
  const [x, set] = useState({
    ...cat.scenarios.normal,
    models,
    seeds: '101, 102, 103',
    algorithms: ['fcfs', 'matching', preset?.mode || 'hierarchical'],
    scenarios: ['normal'],
    custom: false,
  })
  const [run, choose] = useState(cat.runs[0]),
    [error, warn] = useState('')
  const update = (k, v) => set({ ...x, [k]: v })
  async function start(ev) {
    ev.preventDefault()
    warn('')
    try {
      const j = await api('job/evaluation', x.custom ? { ...x, scenarios: ['normal'] } : x)
      track(j)
      choose(j.name)
    } catch (e) {
      warn(e.message)
    }
  }
  const selected = cat.runs.includes(run) ? run : cat.runs[0]
  return (
    <>
      <div className="pageTitle">
        <div>
          <h1>Research evaluation</h1>
          <p>Compare schedulers on matched test scenarios.</p>
        </div>
      </div>
      <Job {...{ job, track }} />
      <div className="grid lab">
        <form className="card inset" onSubmit={start}>
          <h2>New experiment</h2>
          <h3>Schedulers</h3>
          <Checks items={cat.modes} values={x.algorithms} set={(v) => update('algorithms', v)} />
          {x.algorithms
            .filter((k) => learned.includes(k))
            .map((k) => (
              <Field key={k} label={label(k) + ' checkpoint'}>
                <select
                  required
                  value={x.models[k]}
                  onChange={(ev) => update('models', { ...x.models, [k]: ev.target.value })}
                >
                  <option value="">Choose checkpoint</option>
                  {cat.models
                    .filter((m) => m.mode === k)
                    .map((m) => (
                      <option key={m.name}>{m.name}</option>
                    ))}
                </select>
              </Field>
            ))}
          <h3>Scenarios</h3>
          {!x.custom && (
            <Checks
              items={Object.keys(cat.scenarios).filter((k) => k !== 'batch')}
              values={x.scenarios}
              set={(v) => update('scenarios', v)}
            />
          )}
          <label className="row">
            <input type="checkbox" checked={x.custom} onChange={() => update('custom', !x.custom)} />
            Use custom conditions
          </label>
          {x.custom && <Numbers state={x} set={set} fields={researchFields} />}
          <Field label="Test seeds">
            <input required value={x.seeds} onChange={(ev) => update('seeds', ev.target.value)} />
          </Field>
          {error && <p className="alert">{error}</p>}
          <button className="primary" disabled={working(job)}>
            <Play size={15} />
            Run evaluation
          </button>
        </form>
        <section className="card inset">
          <h2>Recorded results</h2>
          {selected ? (
            <>
              <Field label="Experiment">
                <select value={selected} onChange={(ev) => choose(ev.target.value)}>
                  {cat.runs.map((k) => (
                    <option key={k}>{k}</option>
                  ))}
                </select>
              </Field>
              <Report key={selected} name={selected} />
            </>
          ) : (
            <p>No recorded experiments yet.</p>
          )}
        </section>
      </div>
    </>
  )
}
