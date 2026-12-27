"""Live operations page with an event-clocked simulation and road map."""
from html import escape
import pandas as pd
import streamlit as st
from ..config import load_config, STANDARD_SCENARIOS
from ..baselines.schedulers import BASELINES
from ..training.evaluate import make_scheduler, LEARNED
from .live import LiveSession
from .map_view import render_map, reported_urgent
from .replay import snapshot
from .ui import hero, kpis, section, checkpoints, LABELS

EVENT_NAMES = {"arrival":"New order arrived", "ready":"Food preparation completed",
               "order_selected":"Order selected", "rider_assigned":"Rider assigned",
               "at_restaurant":"Rider reached restaurant", "pickup":"Food picked up",
               "delivery":"Delivery completed", "deadline":"Order reached deadline",
               "expiry":"Order expired", "cutoff":"Simulation cutoff",
               "dispatch":"Dispatch selected", "no_feasible":"No feasible rider available",
               "rider_offline":"Rider went offline", "rider_online":"Rider returned",
               "traffic_change":"Simulated traffic changed"}

def create_live(scenario, seed, algorithm, checkpoint):
    cfg = load_config("config/default_config.yaml", scenario)
    if algorithm in ("numeric", "fcfs", "edf", "greedy", "matching"):
        cfg.llm.mode = "neutral"
    scheduler = make_scheduler(algorithm, {algorithm: checkpoint}, "cpu")
    return LiveSession(cfg, seed, scheduler, algorithm)

def ensure_live():
    if "city_live" not in st.session_state:
        paths = checkpoints()
        preferred = "checkpoints/hyderabad_hierarchical.pt"
        algorithm = "hierarchical" if preferred in paths else "matching"
        try:
            st.session_state.city_live = create_live("normal", 101, algorithm, preferred)
        except (ValueError, OSError, RuntimeError):
            st.session_state.city_live = create_live("normal", 101, "matching", "")
    return st.session_state.city_live

def live_page():
    live = ensure_live()
    with st.expander("Simulation settings", expanded=False):
        paths = checkpoints()
        with st.form("city_settings"):
            a,b,c = st.columns(3)
            scenario = a.selectbox("Scenario", STANDARD_SCENARIOS, index=list(STANDARD_SCENARIOS).index(live.env.config.simulation.scenario)
                                   if live.env.config.simulation.scenario in STANDARD_SCENARIOS else 1)
            seed = b.number_input("Random seed", min_value=0, value=int(live.seed), step=1)
            algs = [*BASELINES, *LEARNED]
            algorithm = c.selectbox("Scheduling algorithm", algs, index=algs.index(live.algorithm),
                                    format_func=lambda x: LABELS[x])
            checkpoint = st.selectbox("Model checkpoint", paths or [""],
                                      index=paths.index("checkpoints/hyderabad_hierarchical.pt")
                                      if "checkpoints/hyderabad_hierarchical.pt" in paths else 0,
                                      disabled=not paths)
            apply = st.form_submit_button("Apply settings", type="primary")
        if apply:
            try:
                if algorithm in LEARNED and not checkpoint:
                    raise ValueError("Train or select a Hyderabad checkpoint in the RL training lab.")
                st.session_state.city_live = create_live(scenario, int(seed), algorithm, checkpoint)
                st.rerun()
            except (ValueError, OSError, RuntimeError, KeyError) as exc:
                st.error(str(exc))
    live = st.session_state.city_live
    @st.fragment(run_every=1.0 if live.playing else None)
    def render_live():
        live.tick()
        env = live.env
        hero("City operations", "Live city simulation",
             "HITEC City–Madhapur · Directed OpenStreetMap roads · Simulated traffic", live.status)
        st.caption(f"Scheduler: {LABELS[live.algorithm]} · Context mode: {env.config.llm.mode}")
        a,b,c,d,e = st.columns([1,1,1,1,2])
        if a.button("Start", disabled=live.started or live.status == "Completed", type="primary"):
            live.play()
            st.rerun()
        if b.button("Pause", disabled=not live.playing):
            live.pause()
            st.rerun()
        if c.button("Resume", disabled=not live.started or live.playing or live.status == "Completed"):
            live.play()
            st.rerun()
        if d.button("Reset"):
            st.session_state.city_live = LiveSession(env.config, live.seed, live.scheduler, live.algorithm)
            st.rerun()
        live.rate = e.select_slider("Simulation speed", options=[0.5,1.0,2.0,4.0,8.0], value=live.rate,
                                    format_func=lambda x: f"{x:g} min/s")
        visible, states, positions, decisions = snapshot(env, live.time)
        completed = [o for o in visible if states[o.id] == "completed"]
        ontime = sum(o.completed_at <= o.deadline for o in completed)
        pending = sum(s == "pending" for s in states.values())
        available = sum(s == "available" for _,s in positions.values())
        active = sum(s not in ("available","offline") for _,s in positions.values())
        unserved = sum(s == "unserved" for s in states.values())
        avg = f"{sum(o.completed_at-o.arrival for o in completed)/len(completed):.1f} min" if completed else "—"
        onrate = f"{100*ontime/len(completed):.0f}%" if completed else "—"
        kpis([("Simulation time", f"{live.time:.1f} min", LABELS[live.algorithm]),
              ("Total orders", len(env.orders), f"{len(visible)} arrived"),
              ("Completed", len(completed), "Delivered orders"), ("Pending", pending, "Awaiting dispatch"),
              ("Unserved", unserved, "Expired or closed"), ("On-time rate", onrate, "Completed orders"),
              ("Average delivery", avg, "Arrival to completion"), ("Riders", available, f"{active} active · {len(positions)-available-active} offline")])
        ids = [o.id for o in visible]
        selected = st.selectbox("Highlight an order", ["Latest dispatch", *ids], key="highlight_order")
        if selected == "Latest dispatch":
            selected = decisions[-1]["order"] if decisions else None
        map_col, event_col = st.columns([3.3, 1.15], gap="medium")
        with map_col:
            section("Hyderabad road network")
            st.iframe(render_map(env, live.time, selected, live.playing, live.rate), height=548)
            st.caption("Boundary 17.425–17.465° N, 78.345–78.395° E · Cached routable road component · No live traffic feed")
            selected_decision = next((d for d in decisions if d["order"] == selected), None)
            if selected_decision:
                st.caption(f"{selected} · {selected_decision['rider']} · Predicted finish "
                           f"{selected_decision['finish']:.1f} min · {selected_decision['distance']:.2f} km")
        with event_col:
            section("Event stream")
            events = [(t,k,i) for t,k,i in env.event_log if t <= live.time and k in EVENT_NAMES and k != "dispatch"]
            if not events:
                st.caption("Events appear as the simulation advances.")
            else:
                st.markdown('<div class="panel">' + ''.join(
                    f'<div class="event"><time>{t:.1f} min</time><b>{escape(EVENT_NAMES[k])}</b><div class="muted">{escape(str(i))}</div></div>'
                    for t,k,i in reversed(events[-9:])) + '</div>', unsafe_allow_html=True)
        section("Order overview")
        filters = st.multiselect("Filter status", ["pending","assigned","picked_up","completed","unserved"],
                                 default=["pending","assigned","picked_up","completed","unserved"])
        by_order = {d["order"]:d for d in decisions}
        rows = []
        for o in visible:
            if states[o.id] not in filters:
                continue
            d = by_order.get(o.id)
            rows.append({"Order":o.id, "Restaurant":o.restaurant.id, "Customer area":f"{o.customer[0]:.4f}, {o.customer[1]:.4f}",
                         "Age (min)":round(live.time-o.arrival,1), "Deadline":round(o.deadline,1),
                         "State":states[o.id], "Context":"Urgent" if reported_urgent(o) else "Standard",
                         "Rider":d["rider"] if d else "—", "Predicted finish":round(d["finish"],1) if d else None,
                         "Unserved reason":o.unserved_reason if states[o.id]=="unserved" else None})
        if rows:
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", height=260)
        else:
            st.caption("No orders match the current filter.")
    render_live()
