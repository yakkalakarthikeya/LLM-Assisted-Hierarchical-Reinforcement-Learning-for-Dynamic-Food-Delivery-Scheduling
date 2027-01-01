# Hyderabad smoke experiment

This folder preserves the recorded CPU smoke comparison. The four trained policies each used 64 dispatch steps, seed 0, rollout 32 and two PPO epochs. Evaluation used the deterministic context fallback, simulated traffic and matched seeds 101 and 102 across nine scenarios and nine schedulers.

- `episodes.csv` contains the 162 individual episode results.
- `summary.csv` contains seed-level means, standard deviations and 95% t intervals.
- `paired_tests.csv` contains recomputed exact paired sign-flip tests against hierarchical PPO, with Holm adjustment. With two seeds, the smallest possible two-sided p-value is 0.5.
- `metadata.json` records the scenario configuration and checkpoint paths.
- The PNG files show delivery time, lateness, distance, unserved orders and reward.
- The mask audit files compare actual masked decisions with counterfactual unmasked choices.
- `training` contains update and completed-episode logs for the four policies.

The checkpoints are in `checkpoints/hyderabad_*.pt` at the project root. These short runs demonstrate the pipeline. Two test seeds and one training seed cannot establish a reliable ranking or a real-world LLM benefit. See `docs/verification.md` and the main README for limitations and reproduction commands.
