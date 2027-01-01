# Verification

## Matched research study

The upgraded comparison completed 5,400 held-out episodes with ten scheduling variants, nine scenarios and 20 paired test seeds. The five independently trained checkpoints for each PPO variant each used 2,048 dispatch steps. The study recorded zero invalid assignments. Local Qwen inference produced 32 validated note bundles with zero failures. The LLM-policy episodes used the strict cache for every order.

The evaluation replaces the constant-difference p-value shortcut with an exact or Monte Carlo sign-flip test. The main research contrasts also report crossed training and test seed intervals. The regression suite passed 34 Python tests and three frontend tests. The production build and local React/API health check passed.

Rolling matching ranked first for on-time coverage. Neither the hierarchy nor model-context comparisons met their prespecified criteria. See the [complete report](../examples/hyderabad_study/report.md) and [protocol](research_study.md).

## Earlier implementation checks

## Executed checks

- `python -m unittest discover -s tests -v` passed 31 tests. The suite covers the cached road graph, directed routes, road-based movement, order events, preparation, outages, feasibility, reward accounting, masked PPO updates, checkpoint stop and resume, baseline evaluation, and the React dashboard's Python API.
- `npm --prefix frontend test` passed three replay tests covering simultaneous decisions, road interpolation, pickup waits, delivery, expiry, rider outages and simulated traffic.
- `npm --prefix frontend run build` built the React production bundle. Browser checks covered the simulation, map, candidate details, walkthrough, rankings, training and research views, including desktop and phone layouts.
- `python scripts/check_lab_job.py` exercised a real background CPU training process and a safe stop request.
- `python scripts/check_dashboard_server.py` verified both the built React page and API health endpoint.
- `python -m compileall -q food_delivery_rl scripts tests` passed.
- Four policies each completed a 64-dispatch CPU training smoke run with a rollout of 32 and two PPO epochs per update.

## Decision replay

With the included hierarchical checkpoint and seed 103, the simultaneous batch contained 50 orders. Four were masked, leaving 46 eligible. Order #12 had a 2.20952% policy probability, followed by #49 at 2.20659%. For #12 the second actor selected R01 at 20.10088%. The next dispatch excluded that rider as busy. The tests check every decision for agreement between the displayed masks, time limits, selected actions and probability distributions. The short training run produced close scores. This illustrates the selection mechanism and does not establish a good policy.

## Controlled comparison

The recorded comparison uses nine schedulers, nine scenarios and two matched test seeds (101 and 102). It contains 162 episode rows and zero recorded invalid assignments. The scenarios include normal and peak demand, preparation delays, traffic disruption, rider shortage, competing urgency, mixed disruption, low demand and unseen demand.

The feasibility audit sampled the hierarchical policy without executing counterfactual invalid actions. Normal demand recorded 21 unmasked invalid choices out of 88 decisions, compared with zero masked invalid choices. Shortage recorded 13 out of 59, compared with zero masked invalid choices. Individual seed results are in the audit CSVs.

The recorded run, plots, metadata, paired tests and training logs are in `examples/hyderabad_smoke`. The original evaluation is in `results/hyderabad_smoke`. The four latest optimizer-bearing checkpoints are in `checkpoints/hyderabad_*.pt`.

These short training runs and two test seeds verify the pipeline. They do not establish policy superiority. For substantive research, train multiple independent seeds for longer, evaluate on more held-out seeds, and report uncertainty and resource costs.

## Scope of verification

The comparison used the deterministic context fallback and simulated traffic. LLM API tests used mocked responses, including malformed output and timeouts. Live LLM API connectivity and CUDA execution were not verified. The controlled comparison predates the React migration. No new performance claims are made from the batch demonstration.

The geographic road data and topology come from the bundled OSM extract. All orders, restaurants, riders, operational messages, traffic and preparation times are simulated. See the README for map boundaries, limitations and reproduction commands.
