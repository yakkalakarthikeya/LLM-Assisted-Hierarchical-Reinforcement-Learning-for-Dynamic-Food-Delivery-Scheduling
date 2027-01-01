# Hyderabad dispatch study

The current protocol evaluates rider reservations and late delivery. The completed 5,400-episode study under `examples/hyderabad_study` used the previous dispatch rules. Its results and model cache are archived.

## Research questions

Does separating order selection from rider assignment improve on-time coverage under a fixed training budget? Do validated language-model features improve coverage over a numerical model or keyword features when the scheduler sees the same operational notes? Can either learned variant improve on rolling matching without trading away service for difficult orders?

Ulmer et al. study dynamic meal delivery with deadlines and uncertain preparation. FoodMatch uses graph-based matching and batching. Prior courier dispatch research uses RL, and LLM-DR uses language models to simulate rider behavior. This project evaluates a specific use of text extraction as input to a feasibility-masked dispatch policy. The literature establishes related problems and methods. It leaves the value of this variant as an empirical question. [Ulmer et al.](https://doi.org/10.1287/trsc.2020.1000) · [FoodMatch](https://arxiv.org/abs/2008.12905) · [RL courier routing and assignment](https://www.sciencedirect.com/science/article/abs/pii/S0360835221007750) · [LLM-DR](https://arxiv.org/abs/2603.12559)

Action branching provides a motivation for factoring a combinatorial choice. The implemented policy is sequential and conditional. The first actor produces scores for orders with a valid rider. The rider actor scores riders for the selected order. The training loss uses the sum of their log probabilities, the shared critic and the same normalized reward. Feasibility and state construction still inspect order–rider pairs. The comparison isolates the architecture under the same hidden width, training budget, observation inputs and reward. The two architectures have different parameter counts. [Action Branching Architectures](https://arxiv.org/abs/1711.08946) · [PPO](https://arxiv.org/abs/1707.06347)

## Success criteria

The primary outcome is **orders delivered by their original deadline divided by every order offered**, expressed as a percentage and averaged equally across simulated scenarios. This treats an unserved order as a failure even if a policy delivers the jobs it accepts quickly.

| Comparison | Minimum gain in on-time coverage |
|---|---:|
| Keyword hierarchical PPO over keyword flat PPO | +1 percentage point |
| Keyword hierarchical PPO over numerical hierarchical PPO | +1 percentage point |
| LLM hierarchical PPO over keyword hierarchical PPO | +1 percentage point |
| Keyword or LLM hierarchical PPO over rolling matching | +2 percentage points |

A comparison meets the rule when the lower endpoint of its 95% interval reaches the minimum gain and its Holm-adjusted p-value is below 0.05. The deployment-style comparison against matching also requires the following simulator guardrails.

- Zero invalid assignments.
- At most 1 percentage point more unserved orders overall.
- At most 5% more rider distance per offered order and at most 0.10 more rider workload imbalance. The imbalance is the standard deviation of rider trip counts divided by the larger of one and the mean trip count.
- At most 3 percentage points more unserved orders in each audited cohort. The cohorts cover delivery windows of 30 minutes or less and restaurant-to-customer road distances of 3 km or more.
- A mean episode p95 decision time of at most 100 ms on the test machine. This covers state construction and scheduler selection. LLM extraction time is measured separately during cache creation.

These thresholds were set before reading the new results to make the decisions interpretable. They are project targets for simulation, and their operational suitability would require a pilot and stakeholder agreement.

## Design and interpretation

- Train each PPO configuration for 2,048 dispatch steps on normal demand with five independent seeds. Use the final checkpoint from every seed. No selection or tuning uses held-out outcomes. Match training exposure across methods using the same environment seed streams.
- Evaluate all saved policies on the same 20 held-out seeds and nine demand scenarios. A shifted demand scenario also holds out a messaging style. The matching, greedy, earliest-deadline, first-come-first-served and fixed-priority baselines run once per test condition. Every arm allows one active trip and one next reservation per rider, uses soft deadlines and drains the queue.
- Compare a flat pair policy, a numerical hierarchical policy, a keyword hierarchical policy, a scarcity-feature ablation and a language-model hierarchical policy when validated model outputs are available. Fixed priority combines age and deadline. Rolling matching considers the same immediate and reserved pickup plans as PPO.
- Resample training and test seed blocks independently, keeping scenarios fixed and candidate/reference outcomes paired. Report a percentile interval on the paired effect. A separate, two-sided sign-flip test works on test-seed differences averaged across the trained checkpoints and is conditional on those checkpoints. Apply Holm correction jointly over the primary comparisons. Add one to the numerator and denominator of simulated permutation p-values. Use exact enumeration for up to 16 pairs, so even two identical nonzero differences produce p = 0.5. Seed-matched rows across scenarios or checkpoints are kept in their blocks. [Agarwal et al. on RL evaluation uncertainty](https://arxiv.org/abs/2108.13264)
- All arms receive the same synthetic operations messages about preparation, pickup access and staffing. The generator uses literal and paraphrased notes. The LLM converts the text into a validated feature vector. The strict study cache requires a genuine model result for every distinct message bundle. Keyword fallback remains available for ordinary cache-only simulation.
- Dispatch uses simulated demand, traffic and exact preparation times on real road geometry. The study tests robustness within these distributions. It lacks independent real-world delivery traces, preparation forecasts under uncertainty, rider acceptance, batching and field validation. Reporting subgroup failure rates detects some service trade-offs. The test cannot establish fairness across populations or rule out all reward exploitation.

### Reward accounting

Each dispatch earns the change in the shared ledger from that assignment until the next decision or episode end. PPO divides that change by the episode’s order count and normalizes minibatch advantages over the rollout. The ledger charges the following costs.

| Event | Cost with the default weights |
|---|---|
| Time open | Elapsed minutes divided by 15 for each pending, assigned or picked-up order |
| Time waiting to dispatch or start a reserved trip | 0.5 × waiting minutes divided by 15 |
| Time beyond deadline | 2 × overdue minutes divided by 15 |
| Distance committed | 0.35 × total route kilometers divided by 5 |
| Late completion | 1 |
| Unserved order | 12 |
| Rejected invalid assignment | 5 |
| Episode workload imbalance | 0.3 × the imbalance measure above |

Sensitivity is 1.5 when the generator marks an order as more sensitive to delay, and 1 otherwise. Agents observe available context and times, while the ledger uses the simulated sensitivity. Both architectures train on identical costs. The success criteria use observable service measures in addition to the reward so that a low simulated cost alone cannot pass the study.

## Reproduce the study

Run these commands from the repository root in PowerShell. The simulator, checkpoints, results and API use the same Python interpreter.

```powershell
$seeds = 11, 10011, 20011, 30011, 40011
foreach ($seed in $seeds) {
    python -m food_delivery_rl.training.study train --seed $seed
    if ($LASTEXITCODE) { throw "Training failed for $seed" }
    $baselineFlag = @()
    if ($seed -eq $seeds[0]) { $baselineFlag = @('--baselines') }
    python -m food_delivery_rl.training.study evaluate --seed $seed @baselineFlag
    if ($LASTEXITCODE) { throw "Evaluation failed for $seed" }
}
python -m food_delivery_rl.training.study report
```

For an LLM arm, start an OpenAI-compatible local model server, then run `python scripts/cache_study_context.py --model MODEL_ALIAS`. For a hosted API, supply its chat completions URL with `--endpoint` and the name of the credential environment variable with `--key-env`. The script sends only the synthetic note corpus. Run training and evaluation for every training seed with `--arms llm`. Run the report with `--arms single numeric keyword keyword_no_scarcity llm`. Keep the model, prompt and cache archive together for reproducibility.

The archived run used Qwen2.5-VL-3B-Instruct in text mode through llama.cpp, with JSON schema constrained output. Its `context_source.json` identifies the exact model revision and records inference for the previous prompt. The current study script builds a new cache for the updated prompt. [Qwen model card](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct)

The study runner writes to `results/hyderabad_reservations_study`. Checkpoint reuse requires the same training settings and budget. Generate fresh model context for the updated prompt before running the LLM arm. The dashboard reads completed comparisons in **Research**.
