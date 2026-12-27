"""Training lab with local background jobs and real checkpoint controls."""
from pathlib import Path
import pandas as pd
import streamlit as st
from ..config import load_config, config_from_dict, STANDARD_SCENARIOS
from ..training.jobs import start_job, copy_checkpoint, ROOT
from ..training.evaluate import LEARNED
from .ui import hero, kpis, section, panel, checkpoints, checkpoint_info, active_job, job_running, set_job, LABELS

def job_panel():
    job = active_job()
    if not job:
        return
    @st.fragment(run_every=2 if job_running() else None)
    def show():
        status = job.status
        previous = st.session_state.get("job_seen_status")
        st.session_state.job_seen_status = status
        if previous in ("Running", "Stopping") and status not in ("Running", "Stopping"):
            st.rerun()
        hero("Background process", f"{job.kind.title()} job", str(job.output.relative_to(ROOT)), status)
        if job.kind == "training" and status == "Running":
            if st.button("Stop training safely", key="stop_training"):
                job.stop()
                st.rerun()
        if st.button("Refresh job status", key="refresh_job"):
            st.rerun()
        with st.expander("Process log", expanded=status.startswith("Failed")):
            st.code(job.tail() or "Waiting for process output.", language="text")
        if status.startswith("Failed"):
            st.error("The job failed. Inspect the process log for details.")
    show()

def training_telemetry():
    section("Training telemetry")
    logs = sorted([*Path("logs").glob("*_training.csv"),
                   *Path("examples/hyderabad_smoke/training").glob("*_training.csv")],
                  key=lambda p:p.stat().st_mtime, reverse=True)
    if not logs:
        st.caption("No training logs are available.")
        return
    job = active_job()
    current = Path("logs") / (job.output.stem + "_training.csv") if job and job.kind == "training" else None
    if current and current.exists() and job_running():
        log = current
        st.caption("Showing the active training run.")
    else:
        log = Path(st.selectbox("Training run", [str(p) for p in logs]))
    try:
        data = pd.read_csv(log)
        if data.empty:
            st.caption("No updates have been recorded.")
            return
        last = data.iloc[-1]
        kpis([("Dispatch steps", int(last.steps), "Recorded updates"),
              ("Completed episodes", int(last.episodes), "Training only"),
              ("Policy loss", f"{last.actor_loss:.4f}", "Joint PPO objective"),
              ("Value loss", f"{last.value_loss:.4f}", "Critic loss")])
        if ("mode" in data and last["mode"] != "single") or any(x in str(log) for x in ("hierarchical", "numeric", "no_scarcity")):
            st.caption(f"Order actor · {int(last['update'])} updates   |   Rider actor · {int(last['update'])} updates. Both share the joint PPO update.")
        st.line_chart(data.set_index("steps")[[c for c in ("actor_loss","value_loss","entropy") if c in data]])
        ep = Path(str(log).replace("_training.csv", "_episodes.csv"))
        if ep.exists():
            episodes = pd.read_csv(ep)
            st.line_chart(episodes.set_index("episode")[["reward","reward_moving_average"]])
        else:
            st.caption("Episode reward history is unavailable for this run.")
        if "validation_reward" in data and data.validation_reward.notna().any():
            st.caption(f"Latest validation reward · {data.validation_reward.dropna().iloc[-1]:.2f}")
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        st.warning(f"Log is being updated or cannot be read: {exc}")

def training_page():
    hero("Model development", "RL training lab",
         "Train on the local CPU or CUDA device, inspect updates and manage checkpoints.")
    job_panel()
    paths = checkpoints()
    section("Training configuration")
    resume = st.checkbox("Resume from a checkpoint")
    chosen = st.selectbox("Resume checkpoint", paths or [""], disabled=not resume or not paths)
    info = None
    if resume and chosen:
        try:
            info = checkpoint_info(chosen)
            panel("Checkpoint selected", f"{LABELS.get(info['mode'], info['mode'])} · {info['steps']} steps")
        except (OSError, RuntimeError, ValueError) as exc:
            st.error(str(exc))
    with st.form("train_config"):
        a,b,c = st.columns(3)
        mode = a.selectbox("Policy", LEARNED, format_func=lambda x: LABELS[x], disabled=resume)
        scenario = b.selectbox("Training scenario", STANDARD_SCENARIOS, index=1, disabled=resume)
        steps = c.number_input("Additional dispatch steps", min_value=1, max_value=100000, value=2048, step=64)
        a,b,c,d = st.columns(4)
        hidden = a.selectbox("Network width", [16,32,64,128], index=2, disabled=resume)
        lr = b.number_input("Learning rate", min_value=0.00001, max_value=0.01, value=0.0003, format="%.5f", disabled=resume)
        rollout = c.number_input("Rollout size", min_value=4, max_value=4096, value=256, step=4, disabled=resume)
        epochs = d.number_input("PPO epochs", min_value=1, max_value=20, value=4, disabled=resume)
        a,b = st.columns(2)
        seed = a.number_input("Training seed", min_value=0, value=0, step=1, disabled=resume)
        device = b.selectbox("Compute device", ["cpu","auto","cuda"])
        submit = st.form_submit_button("Train", type="primary", disabled=job_running())
    if submit:
        try:
            if resume:
                if not info or not info["has_optimizer"]:
                    raise ValueError("Select a latest checkpoint with optimizer state.")
                cfg = config_from_dict(info["config"])
                if cfg.simulation.network != "hyderabad":
                    raise ValueError("Legacy grid checkpoints cannot resume Hyderabad training.")
                mode, scenario = info["mode"], cfg.simulation.scenario
            else:
                cfg = load_config("config/default_config.yaml", scenario)
                cfg.ppo.hidden, cfg.ppo.learning_rate = int(hidden), float(lr)
                cfg.ppo.rollout, cfg.ppo.epochs = int(rollout), int(epochs)
            args = ["--mode", mode, "--scenario", scenario, "--steps", str(steps),
                    "--seed", str(seed), "--device", device]
            if resume:
                args += ["--resume", chosen]
            set_job(start_job("training", cfg, args))
            st.rerun()
        except (OSError, ValueError, RuntimeError) as exc:
            st.error(str(exc))
    job = active_job()
    refresh = 2 if job and job.kind == "training" and job_running() else None
    st.fragment(run_every=refresh)(training_telemetry)()
    section("Checkpoint library")
    selected = st.selectbox("Checkpoint", paths or [""], disabled=not paths, key="lab_checkpoint")
    selected_info = None
    if selected:
        try:
            selected_info = checkpoint_info(selected)
            panel("Model record", f"{LABELS.get(selected_info['mode'], selected_info['mode'])} · "
                  f"{selected_info['steps']} steps · {selected_info['config']['simulation'].get('network', 'grid')} network")
        except (OSError, RuntimeError, ValueError) as exc:
            st.error(str(exc))
    a,b = st.columns(2)
    if a.button("Load checkpoint", disabled=not selected_info):
        try:
            from .pages_live import create_live
            if selected_info["config"]["simulation"].get("network", "grid") != "hyderabad":
                raise ValueError("This is a legacy grid checkpoint. Train a Hyderabad model for the live map.")
            live = st.session_state.get("city_live")
            st.session_state.city_live = create_live(live.env.config.simulation.scenario if live else "normal",
                live.seed if live else 101, selected_info["mode"], selected)
            st.session_state.loaded_checkpoint = selected
            st.success("Checkpoint loaded into the live simulation.")
        except (OSError, ValueError, RuntimeError) as exc:
            st.error(str(exc))
    name = b.text_input("Copy checkpoint as", placeholder="model_review")
    if st.button("Save checkpoint copy", disabled=not selected_info or not name):
        try:
            st.success(f"Saved {copy_checkpoint(selected, name).name}")
            st.rerun()
        except (OSError, ValueError) as exc:
            st.error(str(exc))
    if st.button("Evaluate selected checkpoint", disabled=not selected_info or job_running()):
        cfg = load_config("config/default_config.yaml", "normal")
        mode = selected_info["mode"]
        set_job(start_job("evaluation", cfg, ["--scenario","normal","--seeds","101","102","103",
                      "--algorithms",mode,"--checkpoint",f"{mode}={selected}"]))
        st.rerun()
