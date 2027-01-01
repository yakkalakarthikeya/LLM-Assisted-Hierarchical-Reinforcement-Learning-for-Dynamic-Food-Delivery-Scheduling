import React, { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import {
  Bike,
  Store,
  MapPin,
  Layers3,
  Maximize2,
  Minimize2,
  Plus,
  Minus,
  LocateFixed,
  Package,
  ArrowRight,
  Clock3,
  Route,
} from 'lucide-react'
import { amount, oid, rid, label } from './model'
import { IconButton } from './ui'

const purple = '#7252e5',
  teal = '#008e82'
const clamp = (x, a, b) => Math.max(a, Math.min(b, x))
function line(ctx, points, xy) {
  for (let i = 0; i < points.length; i++) {
    const [x, y] = xy(points[i])
    if (i) ctx.lineTo(x, y)
    else ctx.moveTo(x, y)
  }
}
function drawBase(el, geo, xy, w, h, zoom, settings) {
  const dpr = Math.min(devicePixelRatio, 2)
  el.width = w * dpr
  el.height = h * dpr
  const c = el.getContext('2d')
  c.scale(dpr, dpr)
  c.fillStyle = '#eeeFEB'
  c.fillRect(0, 0, w, h)
  c.lineJoin = 'round'
  c.lineCap = 'round'
  for (const [kind, points] of geo.areas) {
    c.beginPath()
    line(c, points, xy)
    c.fillStyle = { water: '#a8daec', business: '#e7e6e6', green: '#c8e4c5' }[kind]
    c.fill()
  }
  const factor = clamp(zoom ** 0.52, 0.7, 2.3)
  for (let level of [0, 1, 2]) {
    c.beginPath()
    for (const [tier, points] of geo.roads) if (tier === level) line(c, points, xy)
    const weight = [1.6, 3.3, 4.2][level] * factor
    c.strokeStyle = level === 2 ? '#d5d4cd' : '#e1e2dd'
    c.lineWidth = weight + 1.25
    c.stroke()
    c.strokeStyle = level === 2 ? '#fffdf8' : '#fff'
    c.lineWidth = weight
    c.stroke()
  }
  if (settings.Boundary) {
    const [a, b, d, e] = geo.bounds,
      [x, y] = xy([d, b]),
      [x2, y2] = xy([a, e])
    c.setLineDash([5, 5])
    c.lineWidth = 1.3
    c.strokeStyle = '#828c9b'
    c.strokeRect(x, y, x2 - x, y2 - y)
    c.setLineDash([])
  }
  if (settings.Labels) {
    const used = []
    c.textAlign = 'center'
    for (const p of [...geo.places, ...(zoom >= 1.45 ? geo.labels : [])]) {
      if (p[2].length > 28 || p[2].toLowerCase() === 'school') continue
      const big = ['HITEC City', 'Gachibowli', 'Kondapur', 'Madhapur', 'Kothaguda', 'Whitefields'].includes(
        p[2],
      )
      const [x, y] = xy(p),
        text = big ? p[2].toUpperCase() : p[2]
      c.font = big ? '650 12px Inter Variable, sans-serif' : '500 10px Inter Variable, sans-serif'
      const radius = c.measureText(text).width / 2
      if (
        x + radius < 0 ||
        x - radius > w ||
        y < 10 ||
        y > h - 4 ||
        used.some(([u, v, r]) => Math.abs(u - x) < r + radius + 9 && Math.abs(v - y) < 27)
      )
        continue
      used.push([x, y, radius])
      c.strokeStyle = '#ffffffd8'
      c.lineWidth = 3
      c.strokeText(text, x, y)
      c.fillStyle = big ? '#69717c' : '#89928e'
      c.fillText(text, x, y)
    }
  }
}
function Track({ route, xy, focus }) {
  return ['approach', 'delivery'].map((key, i) => {
    const points = route[key].points.map((p) => xy(p).join(',')).join(' ')
    return (
      <g key={key} opacity={focus ? 1 : 0.45}>
        <polyline points={points} stroke="white" strokeWidth={focus ? 8 : 5} />
        <polyline
          points={points}
          stroke={i ? purple : teal}
          strokeDasharray={i ? 'none' : '7 6'}
          strokeWidth={focus ? 4.5 : 2.5}
        />
      </g>
    )
  })
}
export default function CityMap({ geo, e, s, focus, setFocus }) {
  const box = useRef(),
    canvas = useRef(),
    drag = useRef(null)
  const [[w, h], resize] = useState([0, 0])
  const [full, setFull] = useState(false),
    [open, layers] = useState(false)
  const [settings, toggle] = useState({
    Customers: true,
    Restaurants: true,
    Riders: true,
    Routes: true,
    Delivered: false,
    Labels: true,
    Boundary: false,
  })
  const [view, change] = useState({ x: 0, y: 0, z: 1 })
  const [hover, tip] = useState(null)
  const order = s.orders.find((o) => o.id === (focus || s.d?.order)),
    d = order?.d
  useLayoutEffect(() => {
    const obs = new ResizeObserver(([entry]) => resize([entry.contentRect.width, entry.contentRect.height]))
    obs.observe(box.current)
    return () => obs.disconnect()
  }, [])
  useEffect(() => {
    const key = (ev) => {
      if (ev.key === 'Escape') {
        setFull(false)
        layers(false)
      }
    }
    document.addEventListener('keydown', key)
    return () => document.removeEventListener('keydown', key)
  }, [])
  const xy = useMemo(() => {
    const [south, west, north, east] = geo.bounds
    const ratio = Math.cos(((north + south) * Math.PI) / 360)
    const scale = Math.min((w - 48) / ((east - west) * ratio), (h - 44) / (north - south)) * view.z
    return (p) => [
      w / 2 + view.x + scale * (p[1] - (west + east) / 2) * ratio,
      h / 2 + view.y - scale * (p[0] - (north + south) / 2),
    ]
  }, [geo, w, h, view])
  useLayoutEffect(() => {
    if (w && h) drawBase(canvas.current, geo, xy, w, h, view.z, settings)
  }, [w, h, xy, geo, settings, view.z])
  function zoom(f, px = 0, py = 0) {
    change((v) => {
      const z = clamp(v.z * f, 0.75, 9),
        k = z / v.z
      return { z, x: px + (v.x - px) * k, y: py + (v.y - py) * k }
    })
  }
  useEffect(() => {
    const el = box.current
    const wheel = (ev) => {
      ev.preventDefault()
      const r = el.getBoundingClientRect()
      zoom(
        Math.exp(-ev.deltaY * 0.0014),
        ev.clientX - r.left - r.width / 2,
        ev.clientY - r.top - r.height / 2,
      )
    }
    el.addEventListener('wheel', wheel, { passive: false })
    return () => el.removeEventListener('wheel', wheel)
  }, [])
  function marker(id, point, kind, icon, text, click, selected = false) {
    const [x, y] = xy(point)
    return (
      <button
        key={id}
        className={'marker ' + kind + (selected ? ' selected' : '')}
        style={{ left: x, top: y }}
        onPointerDown={(ev) => ev.stopPropagation()}
        onMouseEnter={() => tip({ x, y, text })}
        onMouseLeave={() => tip(null)}
        onFocus={() => tip({ x, y, text })}
        onBlur={() => tip(null)}
        onClick={() => {
          click?.()
          tip({ x, y, text })
        }}
        aria-label={text}
      >
        {icon}
        {selected && kind.startsWith('bike') && <span className="markerID">{rid(id)}</span>}
        {selected && kind.startsWith('customer') && <span className="markerID">{oid(id)}</span>}
      </button>
    )
  }
  return (
    <section className={'card mapCard' + (full ? ' full' : '')}>
      <div className="cardHead">
        <h2>Delivery map</h2>
        <span className="location row">
          <MapPin size={14} />
          Hyderabad
        </span>
        <div className="push row">
          <button className="layers" onClick={() => layers(!open)}>
            <Layers3 size={15} />
            Layers
          </button>
          <IconButton
            title={full ? 'Exit full screen' : 'Expand map'}
            icon={full ? Minimize2 : Maximize2}
            onClick={() => setFull(!full)}
          />
        </div>
        {open && (
          <div className="popover">
            {Object.entries(settings).map(([key, on]) => (
              <label key={key}>
                <input type="checkbox" checked={on} onChange={() => toggle({ ...settings, [key]: !on })} />
                {key}
              </label>
            ))}
          </div>
        )}
      </div>
      <div
        className="mapBox"
        ref={box}
        onPointerDown={(ev) => {
          layers(false)
          tip(null)
          drag.current = { x: ev.clientX - view.x, y: ev.clientY - view.y }
          ev.currentTarget.setPointerCapture(ev.pointerId)
        }}
        onPointerMove={(ev) => {
          const a = drag.current
          if (a) change({ ...view, x: ev.clientX - a.x, y: ev.clientY - a.y })
        }}
        onLostPointerCapture={() => (drag.current = null)}
      >
        <canvas ref={canvas} aria-label="HITEC City and Madhapur street map" />
        <svg className="tracks" fill="none" strokeLinecap="round" strokeLinejoin="round">
          {settings.Routes &&
            s.riders.map((r) =>
              r.active && r.active !== d ? <Track key={r.id} xy={xy} route={r.active.route} /> : null,
            )}
          {settings.Routes && d && <Track xy={xy} route={d.route} focus />}
        </svg>
        {s.orders.map((o) => {
          const selected = o.id === order?.id
          if (
            !settings.Customers ||
            (!selected && (o.state === 'unserved' || (o.state === 'completed' && !settings.Delivered)))
          )
            return null
          const state = o.state === 'completed' ? 'delivered' : o.state === 'reserved' ? 'reserved' : 'customer'
          return marker(
            o.id,
            o.point,
            'customer ' + state,
            selected ? <MapPin size={16} /> : null,
            'Order ' + oid(o.id) + ' · ' + label(o.state),
            () => setFocus(o.id),
            selected,
          )
        })}
        {settings.Restaurants &&
          e.restaurants.map((r) => {
            const delayed = s.orders.some(
              (o) => o.restaurant === r.id && o.ready > s.time && o.ready - o.arrival > e.prepMax,
            )
            return marker(
              r.id,
              r.point,
              'shop' + (delayed ? ' delayed' : ''),
              <Store size={15} />,
              'Restaurant ' + r.id + (delayed ? ' · delayed' : ''),
              null,
              r.id === order?.restaurant,
            )
          })}
        {settings.Riders &&
          s.riders.map((r) =>
            marker(
              r.id,
              r.point,
              'bike ' + r.state,
              <Bike size={17} />,
              rid(r.id) + ' · ' + label(r.state) + (r.reserved ? ' · Next ' + oid(r.reserved.order) : ''),
              () => r.active && setFocus(r.active.order),
              r.id === d?.rider,
            ),
          )}
        {hover && (
          <div
            className="mapTip"
            style={{ left: clamp(hover.x, 83, w - 83), top: hover.y < 62 ? hover.y + 23 : hover.y - 51 }}
          >
            {hover.text}
          </div>
        )}
        <div className="mapZoom" onPointerDown={(ev) => ev.stopPropagation()}>
          <IconButton title="Zoom in" icon={Plus} onClick={() => zoom(1.35)} />
          <IconButton title="Zoom out" icon={Minus} onClick={() => zoom(0.74)} />
          <IconButton
            title="Fit simulation area"
            icon={LocateFixed}
            onClick={() => change({ x: 0, y: 0, z: 1 })}
          />
        </div>
        <div className="mapPill">
          <i /> Simulated traffic · {amount(s.traffic, 1)}×
        </div>
        <a
          className="credit"
          href="https://www.openstreetmap.org/copyright"
          target="_blank"
          rel="noreferrer"
          onPointerDown={(ev) => ev.stopPropagation()}
        >
          © OpenStreetMap contributors
        </a>
      </div>
      <div className="legend row">
        <span>
          <Store size={15} color="#ef6628" /> Restaurant
        </span>
        <span>
          <Bike size={16} color={teal} /> Rider
        </span>
        <span>
          <i />
          Customer
        </span>
        <span>
          <i className="reserved" />
          Reserved order
        </span>
        <span>
          <b />
          Pickup
        </span>
        <span>
          <b className="solid" />
          Delivery
        </span>
      </div>
      <div className="routeLine row">
        {order ? (
          <>
            <Package size={17} /> <strong>{oid(order.id)}</strong>
            {d ? (
              <>
                <ArrowRight size={15} />
                <Bike size={17} /> <strong>{rid(d.rider)}</strong>
                {order.state === 'reserved' && <span className="badge reserved">Pickup reserved</span>}
                <span className="row">
                  <Route size={15} />
                  {amount(d.distance, 2)} km
                </span>
                <span className="row">
                  <Clock3 size={15} />
                  {amount(d.finish - d.time)} min
                </span>
              </>
            ) : (
              <span>{label(order.state)}</span>
            )}
            {focus && (
              <button className="link push" onClick={() => setFocus(null)}>
                Follow decision
              </button>
            )}
          </>
        ) : (
          <span>Choose an order on the map to see its route.</span>
        )}
      </div>
    </section>
  )
}
