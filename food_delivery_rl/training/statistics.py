"""Seed-paired summaries, t intervals and paired randomization tests."""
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

def paired_randomization(differences, draws=49999):
    """Two-sided test of the mean difference under pairwise exchangeability."""
    diff = np.asarray(differences, dtype=float)
    if diff.ndim != 1 or len(diff) < 2 or not np.isfinite(diff).all():
        raise ValueError("A paired test needs at least two finite differences")
    observed = abs(diff.sum())
    tolerance = np.finfo(float).eps * max(1, np.abs(diff).sum()) * 8
    if len(diff) <= 16:
        codes = np.arange(2**len(diff), dtype=np.uint32)[:, None]
        signs = 2 * ((codes >> np.arange(len(diff))) & 1).astype(np.int8) - 1
        return float(np.mean(np.abs(signs @ diff) >= observed - tolerance)), "exact sign flip"
    rng = np.random.default_rng(918421)
    signs = 2 * rng.integers(0, 2, size=(draws, len(diff)), dtype=np.int8) - 1
    hits = np.count_nonzero(np.abs(signs @ diff) >= observed - tolerance)
    return (int(hits) + 1) / (draws + 1), "Monte Carlo sign flip"


def holm_adjust(rows):
    """Adjust one predeclared family in place."""
    previous = 0.0
    for rank, row in enumerate(sorted(rows, key=lambda item: item["p"])):
        previous = max(previous, min(1.0, row["p"] * (len(rows)-rank)))
        row["p_holm"] = previous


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
        p, method = paired_randomization(diff)
        result.append(dict(scenario=scenario, algorithm=algorithm, reference=reference,
                           metric=metric, n=len(seeds), mean_difference=float(diff.mean()), method=method,
                           p=p, p_holm=0.0))
    # One family across scenarios and algorithms for the chosen metric and reference.
    holm_adjust(result)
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
