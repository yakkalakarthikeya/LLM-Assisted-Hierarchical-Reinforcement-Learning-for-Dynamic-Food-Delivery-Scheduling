# Hyderabad study results

This directory holds the matched-seed comparison and the protocol metadata.

- `episodes.csv` contains individual test results and identifies each training seed.
- `summary.csv` reports overall and per-scenario averages with 95% seed bootstrap intervals.
- `paired_tests.csv` records the prespecified primary contrasts, practical margins, paired sign-flip tests and Holm adjustments.
- `guardrails.csv` shows the service, workload, distance and latency checks against rolling matching.
- `report.md` summarizes the results and evidence limits.
- `on_time_coverage.png` shows the primary outcome by scenario.
- `context_source.json` and `llm_cache.json` preserve the actual local Qwen outputs used by the LLM arm.

The **Research** tab opens this experiment as `hyderabad_study`. See the [study design](../../docs/research_study.md) for the criteria, related work and reproduction steps.
