"""Inspect recorded decisions without inventing model explanations."""
from html import escape
import pandas as pd
import streamlit as st
from .pages_live import ensure_live
from .replay import snapshot
from .ui import hero, kpis, section, panel, LABELS
from ..scheduling.state import ORDER_NAMES

def inspector_page():
    live = ensure_live()
    env = live.env
    _, states, _, decisions = snapshot(env, live.time)
    hero("Decision analysis", "AI decision inspector",
         "Review recorded policy outputs, context validation and delivery outcomes.", LABELS[live.algorithm])
    if not decisions:
        st.info("Advance the live simulation to record a dispatch decision.")
        return
    ids = [d["order"] for d in decisions]
    chosen = st.selectbox("Dispatch record", ids, index=len(ids)-1)
    d = next(d for d in decisions if d["order"] == chosen)
    order = env.order_by_id[chosen]
    detail = d["details"].get("inspection", {})
    ctx = detail.get("context", {})
    learned = detail.get("scheduler") == "LearnedScheduler"
    stages = ["Operational text", "Context validation", "Order policy" if learned else "Order rule",
              "Feasibility", "Rider policy" if learned else "Rider rule", "Execution", "Reward"]
    st.markdown('<div class="flow">' + ''.join(f'<span>{i+1} · {escape(s)}</span>' for i,s in enumerate(stages)) +
                '</div>', unsafe_allow_html=True)
    kpis([("Selected order", chosen, f"At {d['time']:.1f} min"),
          ("Assigned rider", d["rider"], "Feasible at dispatch"),
          ("Predicted finish", f"{d['finish']:.1f} min", f"{d['distance']:.2f} km route"),
          ("Outcome", states.get(chosen, "pending").replace("_"," ").title(),
           f"Deadline {order.deadline:.1f} min")])
    left, right = st.columns([1,1], gap="large")
    with left:
        section("Operational context")
        for message in order.messages:
            st.write(message)
        parsed = ctx.get("parsed", {})
        if parsed:
            source = {"api":"Live API", "cached":"Cached API", "fallback":"Deterministic mock",
                      "neutral":"Disabled"}.get(parsed.get("source"), "Unknown")
            panel("Context source", f"{source} · {ctx.get('validation', 'unknown')} · {ctx.get('latency_ms', 0):.1f} ms")
            st.write(parsed.get("summary", ""))
            for name, key in (("Contextual urgency","contextual_urgency"), ("Delay risk","delay_risk"),
                              ("Pickup disruption","pickup_disruption"), ("Confidence","confidence")):
                value = float(parsed.get(key, 0))
                st.caption(f"{name} · {value:.2f}")
                st.progress(value)
            st.caption(f"Exception flag · {parsed.get('exception_flag', 0)}")
        else:
            st.caption("No context record was captured for this dispatch.")
        with st.expander("Developer details"):
            st.json(ctx)
    with right:
        section("Selection record")
        if learned:
            panel("Observed policy output", "Probabilities are the masked policy distribution at dispatch. They do not establish causal explanations.")
            st.write(f"Order probability · {detail.get('selected_order_probability', 0):.3f}")
            st.write(f"Conditional rider probability · {detail.get('selected_rider_probability', 0):.3f}")
        else:
            panel("Baseline decision", f"{LABELS[live.algorithm]} selected this pair using its configured scheduling rule.")
        features = detail.get("order_features", [])
        if features:
            st.caption("Normalized order features at selection")
            for name, value in zip(ORDER_NAMES, features):
                st.markdown(f'<div class="feature"><span>{escape(name.replace("_"," ").title())}</span><b>{value:.3f}</b></div>',
                            unsafe_allow_html=True)
    section("Candidate orders")
    orders = detail.get("orders", [])
    if orders:
        st.dataframe(pd.DataFrame(orders).rename(columns={"probability":"Policy probability"}),
                     hide_index=True, width="stretch")
    section("Candidate riders for selected order")
    riders = detail.get("riders", [])
    if riders:
        st.dataframe(pd.DataFrame(riders).rename(columns={"completion":"Predicted finish", "probability":"Policy probability"}),
                     hide_index=True, width="stretch")
    section("Delivery outcome and reward")
    actual = f"{order.completed_at:.1f} min" if order.completed_at is not None and order.completed_at <= live.time else "Not yet delivered"
    st.write(f"Actual completion · {actual}")
    if d.get("reward_end_time", float("inf")) <= live.time:
        components = d.get("reward_components", {})
        if components:
            frame = pd.DataFrame({"Component":list(components), "Reward change":list(components.values())})
            st.bar_chart(frame.set_index("Component"))
            st.caption("The components cover the interval from this dispatch to the next decision or episode end.")
        else:
            st.caption("No reward terms changed in this interval.")
    else:
        st.caption("The transition reward will be available when the simulation reaches the next decision.")
    with st.expander("Developer record"):
        st.json({"dispatch":{k:v for k,v in d.items() if k not in ("route","details")}, "details":d["details"]})
