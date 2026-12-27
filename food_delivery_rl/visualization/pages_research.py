"""Research evaluation workspace for controlled, reproducible comparisons."""
from pathlib import Path
import json
import altair as alt
import pandas as pd
import streamlit as st
from ..config import load_config, STANDARD_SCENARIOS
from ..baselines.schedulers import BASELINES
from ..training.evaluate import LEARNED
from ..training.jobs import start_job
from .ui import hero, section, panel, checkpoints, checkpoint_info, job_running, set_job, LABELS
from .pages_training import job_panel

def road_models(mode):
    result = []
    for path in checkpoints():
        try:
            info = checkpoint_info(path)
            if info["mode"] == mode and info["config"]["simulation"].get("network", "grid") == "hyderabad":
                result.append(path)
        except (OSError, ValueError, RuntimeError, EOFError):
            continue
    return result

def comparison_chart(frame, metric):
    chart = alt.Chart(frame).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
        x=alt.X("scenario:N", title=None, axis=alt.Axis(labelAngle=-20)),
        xOffset="algorithm:N", y=alt.Y("mean:Q", title=metric.replace("_"," ").title()),
        color=alt.Color("algorithm:N", title="Scheduler", scale=alt.Scale(
            range=["#46c9b0","#64a9ee","#e0b36b","#a48be2","#eb8186","#78c7d4","#9db779","#d49bc5","#9faec2"])),
        tooltip=["scenario","algorithm","n",alt.Tooltip("mean:Q",format=".2f"),
                 alt.Tooltip("std:Q",format=".2f"),alt.Tooltip("ci95_low:Q",format=".2f"),
                 alt.Tooltip("ci95_high:Q",format=".2f")])
    error = alt.Chart(frame).mark_errorbar(color="#aebed0", ticks=True).encode(
        x="scenario:N", xOffset="algorithm:N", y="ci95_low:Q", y2="ci95_high:Q")
    st.altair_chart((chart + error).properties(height=350), width="stretch")

def report_text(meta, frame, metric):
    lines = ["# Hyderabad food delivery evaluation", "", f"Metric: {metric}",
             f"Seeds: {', '.join(map(str, meta.get('seeds', [])))}", "",
             "| Scenario | Scheduler | Mean | SD | 95% CI |", "|---|---|---:|---:|---|"]
    for _, r in frame.iterrows():
        lines.append(f"| {r.scenario} | {r.algorithm} | {r['mean']:.2f} | {r['std']:.2f} | "
                     f"{r.ci95_low:.2f} – {r.ci95_high:.2f} |")
    lines += ["", "Metrics are calculated from recorded simulator episodes. Traffic is simulated.",
              "Small seed counts and short training runs limit conclusions."]
    return "\n".join(lines)

def research_page():
    hero("Experiment workspace", "Research evaluation",
         "Compare schedulers on matched seeds and export the recorded evidence.")
    job_panel()
    section("Experiment configuration")
    custom = st.checkbox("Use custom operating conditions")
    base = st.selectbox("Scenario" if custom else "Scenarios" , STANDARD_SCENARIOS, index=1) if custom else None
    selected_scenarios = ([base] if custom else st.multiselect("Evaluation scenarios", STANDARD_SCENARIOS,
                           default=["normal","peak","mixed"]))
    algorithms = st.multiselect("Schedulers", [*BASELINES,*LEARNED], default=list(BASELINES),
                                format_func=lambda x:LABELS[x])
    models = {}
    for name in algorithms:
        if name in LEARNED:
            choices = road_models(name)
            models[name] = st.selectbox(f"{LABELS[name]} checkpoint", choices or [""], key=f"eval_{name}",
                                        disabled=not choices)
            if not choices:
                st.caption(f"No Hyderabad checkpoint is available for {LABELS[name]}.")
    seed_text = st.text_input("Test seeds", "101, 102, 103")
    cfg = load_config("config/default_config.yaml", base if custom else "normal")
    if custom:
        with st.expander("Custom simulation parameters", expanded=True):
            a,b,c = st.columns(3)
            cfg.simulation.orders = a.number_input("Order demand", min_value=1, max_value=500, value=cfg.simulation.orders)
            cfg.simulation.riders = b.number_input("Rider count", min_value=1, max_value=100,
                                                    value=cfg.simulation.riders-cfg.simulation.rider_shortage)
            cfg.simulation.restaurants = c.number_input("Restaurants", min_value=1, max_value=100, value=cfg.simulation.restaurants)
            cfg.simulation.rider_shortage = 0
            cfg.simulation.outage_riders = 0
            a,b,c = st.columns(3)
            cfg.simulation.traffic = a.number_input("Traffic multiplier", min_value=0.1, max_value=5.0, value=float(cfg.simulation.traffic))
            cfg.simulation.prep_delay = b.number_input("Preparation delay (min)", min_value=0.0, max_value=60.0, value=float(cfg.simulation.prep_delay))
            cfg.simulation.deadline_min = c.number_input("Minimum deadline (min)", min_value=1.0, max_value=180.0, value=float(cfg.simulation.deadline_min))
            cfg.simulation.deadline_max = max(cfg.simulation.deadline_min, st.number_input(
                "Maximum deadline (min)", min_value=1.0, max_value=180.0, value=float(cfg.simulation.deadline_max)))
            cfg.simulation.scenario = "custom"
    if st.button("Run evaluation", type="primary", disabled=job_running()):
        try:
            seeds = [int(x.strip()) for x in seed_text.split(",")]
            if not algorithms or not selected_scenarios or len(seeds) < 2 or len(seeds) != len(set(seeds)) or min(seeds) < 0:
                raise ValueError("Select schedulers and scenarios, and enter at least two distinct nonnegative seeds.")
            if any(not p for p in models.values()):
                raise ValueError("Train or select a Hyderabad checkpoint for every learned scheduler.")
            args = ["--scenario", "custom"] if custom else ["--scenarios", *selected_scenarios]
            args += ["--seeds", *map(str,seeds), "--algorithms", *algorithms]
            for name,path in models.items():
                args += ["--checkpoint", f"{name}={path}"]
            if "hierarchical" not in algorithms:
                args += ["--reference", algorithms[0]]
            set_job(start_job("evaluation", cfg, args))
            st.rerun()
        except (ValueError, OSError, RuntimeError) as exc:
            st.error(str(exc))
    section("Recorded results")
    files = sorted([*Path("results").glob("**/summary.csv"),
                    *Path("examples/hyderabad_smoke").glob("summary.csv")],
                   key=lambda p:p.stat().st_mtime, reverse=True)
    available = []
    for p in files:
        meta = p.parent / "metadata.json"
        if meta.exists():
            try:
                m = json.loads(meta.read_text(encoding="utf-8"))
                if any(c["simulation"].get("network", "grid") == "hyderabad" for c in m["scenarios"].values()):
                    available.append(p)
            except (ValueError, KeyError, OSError):
                pass
    if not available:
        st.info("Run an evaluation to create a Hyderabad results record. Legacy grid results are excluded.")
        return
    path = Path(st.selectbox("Evaluation run", [str(p) for p in available]))
    meta = json.loads((path.parent/"metadata.json").read_text(encoding="utf-8"))
    modes = sorted({c.get("llm", {}).get("mode", "unknown") for c in meta["scenarios"].values()})
    st.caption(f"Configured context mode · {', '.join(modes)}. Numerical and selected baseline runs disable context.")
    data = pd.read_csv(path)
    metric = st.selectbox("Metric", ["average_delivery_minutes","on_time_percent","late_percent",
        "p90_delivery_minutes","p95_delivery_minutes","average_lateness_minutes","completed","unserved",
        "rider_distance_km","workload_imbalance","scheduling_latency_ms","llm_latency_ms",
        "llm_cost_estimate","invalid_assignments","reward"])
    if metric not in set(data.metric):
        st.caption("This metric was not recorded for the selected run.")
        return
    subset = data[data.metric == metric]
    comparison_chart(subset, metric)
    st.caption("Bars show episode means. Whiskers show 95% t intervals across matched test seeds.")
    st.dataframe(subset, hide_index=True, width="stretch")
    a,b,c = st.columns(3)
    a.download_button("Export summary CSV", path.read_bytes(), "summary.csv", "text/csv")
    b.download_button("Export episodes CSV", (path.parent/"episodes.csv").read_bytes(), "episodes.csv", "text/csv")
    c.download_button("Download research report", report_text(meta, subset, metric), "research_report.md", "text/markdown")
    with st.expander("Experiment configuration"):
        st.json(meta)
