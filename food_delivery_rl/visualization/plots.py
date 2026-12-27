"""Plots derived from evaluation CSV summaries."""
from pathlib import Path
import csv

PLOT_METRICS = {
    "average_delivery_minutes": ("comparison.png", "Average delivery time (minutes)"),
    "late_percent": ("lateness.png", "Late deliveries (%)"),
    "unserved": ("unserved.png", "Unserved orders"),
    "rider_distance_km": ("distance.png", "Rider distance (km)"),
    "reward": ("reward.png", "Episode reward"),
}

def comparison_plot(summary, output, metric="average_delivery_minutes"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [r for r in summary if r["metric"] == metric]
    if not rows:
        return
    scenarios = list(dict.fromkeys(r["scenario"] for r in rows))
    algorithms = list(dict.fromkeys(r["algorithm"] for r in rows))
    fig, ax = plt.subplots(figsize=(max(7, len(scenarios)*2), 4.8))
    width = 0.8 / len(algorithms)
    for i, algorithm in enumerate(algorithms):
        subset = {r["scenario"]: r for r in rows if r["algorithm"] == algorithm}
        x, y, err = [], [], []
        for j, scenario in enumerate(scenarios):
            if scenario not in subset:
                continue
            r = subset[scenario]
            x.append(j - 0.4 + width*(i+0.5))
            y.append(r["mean"])
            half = (r["ci95_high"]-r["ci95_low"])/2
            err.append(half if half == half else 0.0)
        ax.bar(x, y, width, yerr=err, capsize=2, label=algorithm)
    ax.set_xticks(range(len(scenarios)), scenarios, rotation=20)
    label = PLOT_METRICS.get(metric, ("", metric))[1]
    ax.set_ylabel(label)
    ax.set_title(f"{label} by scenario and scheduler")
    ax.legend(fontsize="small", ncol=min(5, len(algorithms)), loc="upper center",
              bbox_to_anchor=(0.5, -0.18))
    fig.tight_layout()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    plt.close(fig)

def render_all(summary, directory):
    for metric, (filename, _) in PLOT_METRICS.items():
        comparison_plot(summary, Path(directory) / filename, metric)

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Render plots from an evaluation summary CSV")
    parser.add_argument("summary")
    args = parser.parse_args()
    path = Path(args.summary)
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in ("mean", "ci95_low", "ci95_high"):
            row[key] = float(row[key])
    render_all(rows, path.parent)
