# Matched Hyderabad dispatch comparison

5 independent training seeds, 2,048 dispatch steps per model, 20 held-out seeds and 9 scenarios.

The primary outcome is on-time delivery as a share of all orders offered.

| Scheduler | On-time coverage |
|---|---:|
| Rolling matching | 59.75% |
| Greedy | 58.59% |
| Keyword hierarchical PPO | 45.12% |
| Keyword PPO without scarcity features | 44.68% |
| Numerical hierarchical PPO | 40.58% |
| Single PPO with keywords | 38.44% |
| LLM hierarchical PPO | 37.68% |
| Fixed urgency | 32.71% |
| First come, first served | 28.89% |
| Earliest deadline | 25.26% |

| Primary contrast | Change (pp) | 95% interval (pp) | Minimum gain (pp) | Criteria met |
|---|---:|---:|---:|---|
| Keyword hierarchical PPO over Single PPO with keywords | +6.68 | -1.82 to +16.35 | 1 | No |
| Keyword hierarchical PPO over Numerical hierarchical PPO | +4.54 | -2.78 to +14.58 | 1 | No |
| LLM hierarchical PPO over Keyword hierarchical PPO | -7.44 | -17.85 to +3.42 | 1 | No |
| Keyword hierarchical PPO over Rolling matching | -14.63 | -18.56 to -10.93 | 2 | No |
| LLM hierarchical PPO over Rolling matching | -22.07 | -29.51 to -14.40 | 2 | No |

Intervals include training and test seed variation. The paired p-values in `paired_tests.csv` are conditional on the trained checkpoints and adjusted across the primary comparisons.

- Keyword hierarchical PPO exceeded the limits for unserved percent, urgent unserved percent, tight unserved percent, long unserved percent.
- LLM hierarchical PPO exceeded the limits for unserved percent, km per offered order, tight unserved percent.

The LLM arm used qwen2.5-vl-3b-q4-k-m to interpret 32 distinct note bundles.
Training and evaluation read the validated outputs from a strict cache.
The p95 model extraction time during sequential cache creation was 5.58 seconds.
Using the existing 0.70 urgency threshold, the model identified the intended urgency signal on 19/32 note bundles, and the keyword rule on 21/32. This diagnostic uses the constructed notes and counts each bundle once.

Traffic, demand, preparation and notes are simulated. The results describe this environment.
