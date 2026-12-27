"""Seed-paired summaries, t intervals and Holm-adjusted paired tests."""
from collections import defaultdict
import csv
from pathlib import Path
import numpy as np
from scipy import stats

def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["scenario"], row["algorithm"]].append(row)
    metrics = [k for k in rows[0] if k not in ("scenario", "algorithm", "seed")] if rows else []
    out = []
    for (scenario, algorithm), items in sorted(groups.items()):
        for metric in metrics:
            x = np.array([r[metric] for r in items], dtype=float)
            sd = float(x.std(ddof=1)) if len(x) > 1 else 0.0
            half = float(stats.t.ppf(.975, len(x)-1) * sd / np.sqrt(len(x))) if len(x) > 1 else float("nan")
            out.append(dict(scenario=scenario, algorithm=algorithm, metric=metric, n=len(x),
                            mean=float(x.mean()), std=sd, ci95_low=float(x.mean()-half), ci95_high=float(x.mean()+half)))
    return out

def paired_tests(rows, reference, metric="average_delivery_minutes"):
    groups = defaultdict(dict)
    for r in rows:
        groups[r["scenario"], r["algorithm"]][r["seed"]] = r[metric]
    result = []
    for (scenario, algorithm), data in sorted(groups.items()):
        if algorithm == reference:
            continue
        ref = groups.get((scenario, reference), {})
        seeds = sorted(set(data) & set(ref))
        if len(seeds) < 2:
            continue
        diff = np.array([data[s]-ref[s] for s in seeds])
        p = (1.0 if np.allclose(diff, 0) else
             (0.0 if np.allclose(diff, diff[0]) else float(stats.ttest_1samp(diff, 0).pvalue)))
        result.append(dict(scenario=scenario, algorithm=algorithm, reference=reference,
                           metric=metric, n=len(seeds), mean_difference=float(diff.mean()), p=p, p_holm=0.0))
    # One family across scenarios and algorithms for the chosen metric and reference.
    previous = 0.0
    for rank, index in enumerate(sorted(range(len(result)), key=lambda i: result[i]["p"])):
        previous = max(previous, min(1.0, result[index]["p"] * (len(result)-rank)))
        result[index]["p_holm"] = previous
    return result

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Rebuild summaries from recorded episode results")
    parser.add_argument("episodes")
    parser.add_argument("--reference", default="hierarchical")
    args = parser.parse_args()
    path = Path(args.episodes)
    with path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for key in row.keys() - {"scenario", "algorithm"}:
            row[key] = float(row[key])
    write_csv(path.parent / "summary.csv", summarize(rows))
    tests = []
    for metric in ("average_delivery_minutes", "unserved", "late_percent", "reward"):
        tests.extend(paired_tests(rows, args.reference, metric))
    if tests:
        write_csv(path.parent / "paired_tests.csv", tests)
