"""Shared visual language for the operations workspace."""
from html import escape
from pathlib import Path
from functools import lru_cache
import streamlit as st
from ..training.evaluate import LEARNED
from ..training.jobs import ROOT

PAGES = ("Live city simulation", "AI decision inspector", "RL training lab", "Research evaluation")
LABELS = {"fcfs":"FCFS", "edf":"Earliest deadline first", "fixed":"Fixed urgency",
          "greedy":"Greedy", "matching":"Rolling matching", "single":"Single PPO",
          "numeric":"Hierarchical · numeric", "hierarchical":"Hierarchical · context",
          "no_scarcity":"PPO · no scarcity features"}
CSS = """
<style>
:root{--ink:#e7eef7;--muted:#9caec2;--panel:#172436;--line:#2a3b50;--teal:#46d4bc}
.stApp{background:#0e1826;color:var(--ink)}
[data-testid="stHeader"]{background:rgba(14,24,38,.92)}
[data-testid="stSidebar"]{background:#111e2e;border-right:1px solid var(--line)}
[data-testid="stSidebar"] .block-container{padding-top:1.6rem}
.block-container{max-width:1600px;padding-top:2rem;padding-bottom:3rem}
h1,h2,h3{letter-spacing:-.035em;color:var(--ink)}
[data-testid="stSidebar"] [role="radiogroup"] label{padding:9px 12px;border-radius:9px;border:1px solid transparent}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){background:#20394a;border-color:#367866;color:#70e6cf}
.brand{font-size:11px;font-weight:800;letter-spacing:.16em;color:#58d8c0;margin-bottom:5px}
.brandname{font-size:24px;font-weight:750;letter-spacing:-.04em;margin-bottom:25px}
.hero{display:flex;align-items:flex-start;justify-content:space-between;gap:16px;margin:4px 0 22px}
.eyebrow{font-size:11px;letter-spacing:.15em;font-weight:750;color:#55d4bd;text-transform:uppercase}
.hero h1{font-size:clamp(26px,3vw,42px);line-height:1.12;margin:5px 0 8px;font-weight:740}
.hero p,.muted{color:var(--muted);font-size:14px;margin:0}
.pill{display:inline-flex;border:1px solid #386456;background:#16372f;color:#78e2c6;
border-radius:100px;padding:5px 11px;font-size:11px;font-weight:700;white-space:nowrap}
.pill.neutral{border-color:#405269;background:#1c2b3d;color:#bacadd}
.kpis{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin:12px 0 22px}
.kpi,.panel{background:var(--panel);border:1px solid var(--line);border-radius:13px}
.kpi{padding:14px 15px;min-height:87px}
.kpi .label{font-size:12px;color:var(--muted);font-weight:550}
.kpi .value{font-size:27px;font-weight:720;letter-spacing:-.04em;line-height:1.3}
.kpi .sub{font-size:11px;color:#92a9bd}
.panel{padding:15px;margin:7px 0}
.section{font-weight:700;font-size:18px;letter-spacing:-.025em;margin:13px 0 8px}
.event{border-left:2px solid #3a6b77;padding:4px 0 9px 11px;margin:5px 0;font-size:13px}
.event time{font-size:10px;color:#91a7bb;display:block}
.flow{display:flex;gap:6px;flex-wrap:wrap;margin:12px 0}
.flow span{background:#1b3041;border:1px solid #345264;border-radius:8px;padding:8px;font-size:12px}
.feature{display:flex;justify-content:space-between;padding:5px 0;border-bottom:1px solid #2a3b50;font-size:13px}
[data-testid="stButton"] button,[data-testid="stDownloadButton"] button{border-radius:9px;border-color:#34495e}
[data-testid="stBaseButton-primary"]{background:#36bda8;color:#09251f;border-color:#36bda8;font-weight:700}
[data-testid="stDataFrame"]{border:1px solid #2a3b50;border-radius:10px;overflow:hidden}
@media(max-width:850px){.kpis{grid-template-columns:repeat(2,minmax(0,1fr))}.hero{flex-wrap:wrap}}
</style>"""

def theme():
    st.markdown(CSS, unsafe_allow_html=True)

def brand():
    st.sidebar.markdown('<div class="brand">URBAN INTELLIGENCE</div><div class="brandname">Dispatch Lab</div>', unsafe_allow_html=True)

def hero(kicker, title, description, badge=None):
    mark = f'<span class="pill">{escape(str(badge))}</span>' if badge else ""
    st.markdown(f'<div class="hero"><div><div class="eyebrow">{escape(kicker)}</div>'
                f'<h1>{escape(title)}</h1><p>{escape(description)}</p></div>{mark}</div>', unsafe_allow_html=True)

def kpis(items):
    html = '<div class="kpis">' + ''.join(
        f'<div class="kpi"><div class="label">{escape(str(label))}</div>'
        f'<div class="value">{escape(str(value))}</div><div class="sub">{escape(str(sub))}</div></div>'
        for label,value,sub in items) + '</div>'
    st.markdown(html, unsafe_allow_html=True)

def section(title):
    st.markdown(f'<div class="section">{escape(title)}</div>', unsafe_allow_html=True)

def panel(title, body):
    st.markdown(f'<div class="panel"><b>{escape(title)}</b><div class="muted">{escape(str(body))}</div></div>',
                unsafe_allow_html=True)

def checkpoints():
    return sorted(str(p.relative_to(ROOT)).replace("\\", "/") for p in (ROOT/"checkpoints").glob("*.pt"))

@lru_cache(maxsize=32)
def _checkpoint_info(path, mtime):
    import torch
    obj = torch.load(path, map_location="cpu", weights_only=True)
    return {k: obj.get(k) for k in ("mode", "kind", "steps", "config", "metadata")} | {
        "has_optimizer": bool(obj.get("optimizer"))}

def checkpoint_info(path):
    p = ROOT / path
    return _checkpoint_info(str(p), p.stat().st_mtime_ns)

def active_job():
    return st.session_state.get("lab_job")

def job_running():
    job = active_job()
    return bool(job and job.status in ("Running", "Stopping"))

def set_job(job):
    st.session_state.lab_job = job
