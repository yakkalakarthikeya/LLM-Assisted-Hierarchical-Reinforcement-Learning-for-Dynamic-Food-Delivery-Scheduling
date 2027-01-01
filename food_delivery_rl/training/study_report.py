"""Matched contrasts and a predeclared decision rule for the dispatch study."""
import csv
import json
from dataclasses import asdict
from hashlib import sha256
from importlib.metadata import version
import platform

import numpy as np

from ..baselines.schedulers import BASELINES
from .statistics import holm_adjust, paired_randomization, write_csv
from .study import ROOT, configuration, protocol

COHORTS = ("tight", "long")
NAMES = dict(fcfs="First come, first served", edf="Earliest deadline", fixed="Fixed priority",
             greedy="Greedy", matching="Rolling matching", single="Single PPO with keywords",
             numeric="Numerical hierarchical PPO", keyword="Keyword hierarchical PPO",
             keyword_no_scarcity="Keyword PPO without scarcity features", llm="LLM hierarchical PPO")
CONTRASTS = (
    ("hierarchy", "keyword", "single", "architecture_min_gain_pp"),
    ("keyword_context", "keyword", "numeric", "context_min_gain_pp"),
    ("llm_context", "llm", "keyword", "context_min_gain_pp"),
    ("keyword_vs_matching", "keyword", "matching", "matching_min_gain_pp"),
    ("llm_vs_matching", "llm", "matching", "matching_min_gain_pp"),
)


def read_episodes(output, arms):
    rows = []
    for path in sorted(output.glob("evaluation_*.csv")):
        with path.open(encoding="utf-8", newline="") as handle:
            for raw in csv.DictReader(handle):
                if raw["algorithm"] not in (*arms, *BASELINES):
                    continue
                keys = ("scenario", "algorithm", "seed", "training_seed")
                row = {key: float(value) for key, value in raw.items() if key not in keys}
                row.update(scenario=raw["scenario"], algorithm=raw["algorithm"], seed=int(raw["seed"]),
                           training_seed=int(raw["training_seed"]) if raw["training_seed"] else None)
                rows.append(row)
    return rows


class MatchedResults:
    def __init__(self, rows, plan, arms):
        self.plan = plan
        self.arms = [*BASELINES, *arms]
        self.rows = {(r["algorithm"], r["scenario"], r["training_seed"], r["seed"]):r for r in rows}
        if len(self.rows) != len(rows):
            raise ValueError("Repeated method, scenario and seed combination")
        for arm in self.arms:
            for scenario in plan["scenarios"]:
                for trained in self.training_seeds(arm):
                    for seed in plan["test_seeds"]:
                        if (arm, scenario, trained, seed) not in self.rows:
                            raise ValueError(f"Missing held-out result: {arm}/{scenario}/{trained}/{seed}")
        rng = np.random.default_rng(79371)
        draws = plan["bootstrap_draws"]
        ntrain = len(plan["train_seeds"])
        ntest = len(plan["test_seeds"])
        self.train_draws = rng.integers(ntrain, size=(draws,ntrain))
        self.test_draws = rng.integers(ntest, size=(draws,ntest))

    def training_seeds(self, arm):
        return [None] if arm in BASELINES else self.plan["train_seeds"]

    def matrix(self, arm, metric, scenarios=None):
        """Rows are training seeds, columns are held-out seeds. Average scenarios equally."""
        scenarios = scenarios or self.plan["scenarios"]
        values = np.array([[[self.rows[arm, scenario, train_seed, seed][metric]
                             for seed in self.plan["test_seeds"]]
                            for train_seed in self.training_seeds(arm)] for scenario in scenarios])
        return values.mean(axis=0)

    def interval(self, matrix):
        """Resample the two seed axes independently, preserving matched pairs and scenarios."""
        training = self.train_draws if matrix.shape[0]>1 else np.zeros((len(self.test_draws),1), dtype=int)
        means = matrix[training[:,:,None], self.test_draws[:,None,:]].mean(axis=(1,2))
        return np.quantile(means, [.025,.975]).tolist()

    def compare(self, name, candidate, baseline, margin):
        pmetric = self.plan["primary"]
        diff = self.matrix(candidate,pmetric) - self.matrix(baseline,pmetric)
        low, high = self.interval(diff)
        p, method = paired_randomization(diff.mean(axis=0))
        return dict(comparison=name, candidate=candidate, baseline=baseline, metric=pmetric,
                    n_train=len(self.training_seeds(candidate)), n_test=diff.shape[1],
                    gain_pp=float(diff.mean()), low_pp=low, high_pp=high, margin_pp=self.plan[margin],
                    method=method, p=p, p_holm=0.0)

    def guardrails(self, arm, comparator):
        rules = [
            ("invalid_assignments", 0, None),
            ("unserved_percent",self.plan["max_unserved_increase_pp"],comparator),
            ("km_per_offered_order",self.matrix(comparator,"km_per_offered_order").mean()
                *self.plan["max_km_per_order_increase_fraction"],comparator),
            ("workload_imbalance",self.plan["max_imbalance_increase"],comparator),
            ("p95_scheduling_latency_ms",self.plan["max_p95_scheduler_ms"],None),
        ] + [(f"{group}_unserved_percent",self.plan["max_hard_order_unserved_increase_pp"],comparator)
             for group in COHORTS]
        output = []
        for metric,limit,reference in rules:
            values = self.matrix(arm,metric)
            change = values - self.matrix(reference,metric) if reference else values
            output.append(dict(candidate=arm, baseline=reference or "", metric=metric,
                               value=float(values.mean()), scored=float(change.mean()), limit=float(limit),
                               passed=bool(change.mean() <= limit + 1e-10)))
        return output

    def summaries(self, metrics):
        rows = []
        for scenario in ["overall", *self.plan["scenarios"]]:
            subset = None if scenario=="overall" else [scenario]
            for arm in self.arms:
                for metric in metrics:
                    values = self.matrix(arm,metric,subset)
                    low, high = self.interval(values)
                    rows.append(dict(scenario=scenario,algorithm=arm,metric=metric,n=values.shape[1],
                                     n_train=values.shape[0] if arm not in BASELINES else 0,
                                     mean=float(values.mean()),std=float(values.mean(axis=0).std(ddof=1)),
                                     ci95_low=low,ci95_high=high))
        return rows


def report_markdown(results, comparisons, checks, context):
    plan = results.plan
    lines = [
        "# Matched Hyderabad dispatch comparison", "",
        f"{len(plan['train_seeds'])} independent training seeds, {plan['training_steps']:,} dispatch steps per model, "
        f"{len(plan['test_seeds'])} held-out seeds and {len(plan['scenarios'])} scenarios.", "",
        "The primary outcome is on-time delivery as a share of all orders offered.", "",
        "| Scheduler | On-time coverage |", "|---|---:|",
    ]
    rankings = [(float(results.matrix(arm,plan["primary"]).mean()), arm) for arm in results.arms]
    lines.extend(f"| {NAMES[arm]} | {value:.2f}% |" for value, arm in sorted(rankings, reverse=True))
    lines.extend(["", "| Primary contrast | Change (pp) | 95% interval (pp) | Minimum gain (pp) | Criteria met |",
                  "|---|---:|---:|---:|---|"])
    for row in comparisons:
        lines.append(f"| {NAMES[row['candidate']]} over {NAMES[row['baseline']]} | {row['gain_pp']:+.2f} "
                     f"| {row['low_pp']:+.2f} to {row['high_pp']:+.2f} | {row['margin_pp']:.0f} "
                     f"| {'Yes' if row['passed'] else 'No'} |")
    lines += ["", "Intervals include training and test seed variation. The paired p-values in "
              "`paired_tests.csv` are conditional on the trained checkpoints and adjusted across the primary comparisons.", ""]
    for arm in sorted({r["candidate"] for r in checks}):
        failures = [r["metric"].replace("_", " ") for r in checks if r["candidate"]==arm and not r["passed"]]
        lines.append(f"- {NAMES[arm]} exceeded the limits for {', '.join(failures)}."
                     if failures else f"- {NAMES[arm]} met the service guardrails against rolling matching.")
    if context:
        lines += ["", f"The LLM arm used {context['model']} to interpret {context['templates']} distinct note bundles.",
                  "Training and evaluation read the validated outputs from a strict cache."]
        if "cold_p95_ms" in context:
            lines.append(f"The p95 model extraction time during sequential cache creation was {context['cold_p95_ms']/1000:.2f} seconds.")
    else:
        lines += ["", "This export contains numerical and keyword variants. An LLM comparison needs validated model outputs."]
    return "\n".join([*lines,"","Traffic, demand, preparation and notes are simulated. The results describe this environment.",""])


def write_report(output, arms):
    plan = protocol()
    rows = read_episodes(output, arms)
    results = MatchedResults(rows, plan, arms)
    comparisons = [results.compare(*spec) for spec in CONTRASTS if spec[1] in arms]
    holm_adjust(comparisons)
    checks = [rule for arm in ("keyword","llm") if arm in arms for rule in results.guardrails(arm,"matching")]
    for row in comparisons:
        row["passed"] = (row["low_pp"] >= row["margin_pp"] and row["p_holm"] < .05
                         and all(rule["passed"] for rule in checks
                                 if rule["candidate"] == row["candidate"] and row["baseline"]=="matching"))
    write_csv(output/"episodes.csv",rows)
    summary = results.summaries(
        [metric for metric in rows[0] if metric not in ("scenario","algorithm","seed","training_seed")])
    write_csv(output/"summary.csv",summary)
    write_csv(output/"paired_tests.csv",comparisons)
    write_csv(output/"guardrails.csv",checks)
    context = None
    sources = output/"context_source.json"
    if "llm" in arms:
        archive = json.loads(sources.read_text(encoding="utf-8"))
        context = {key:archive.get(key) for key in ("model","model_source","templates","stats")}
        latencies = [r["latency_ms"] for r in archive["records"].values() if r["parsed"]["source"]=="api"]
        if latencies:
            context["cold_p95_ms"] = float(np.percentile(latencies,95))
        if any(r["llm_cache_hits"] != r["offered_orders"] for r in rows if r["algorithm"]=="llm"):
            raise ValueError("LLM study episodes must use real cached context for every order")
    meta = dict(seeds=plan["test_seeds"], training_seeds=plan["train_seeds"], algorithms=results.arms,
                reservations=True,
                scenarios={s:asdict(configuration(s,"keyword",output)) for s in plan["scenarios"]},
                protocol=plan, comparisons=comparisons, guardrails=checks, llm=context,
                interval_method="Crossed training/test seed bootstrap with scenarios held fixed",
                p_value_scope="Paired over held-out seeds, conditional on the trained checkpoints",
                runtime=dict(python=platform.python_version(), torch=version("torch"), device="cpu",
                             platform=platform.system()),
                road_data_sha256=sha256((ROOT/configuration("normal","keyword",output).simulation.map_path)
                                        .read_bytes()).hexdigest(),
                reference="matching")
    (output/"metadata.json").write_text(json.dumps(meta,indent=2),encoding="utf-8")
    (output/"report.md").write_text(report_markdown(results,comparisons,checks,context),encoding="utf-8")
    from ..visualization.plots import render_all
    render_all([r for r in summary if r["scenario"] != "overall"],output)
    print(f"Reported {len(rows)} matched episode rows",flush=True)
