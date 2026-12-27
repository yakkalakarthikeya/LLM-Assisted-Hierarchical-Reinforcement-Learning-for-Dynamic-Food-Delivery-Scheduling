# Verification

## Executed checks

- `python -m unittest discover -s tests -v` passed 26 tests. The suite covers the cached road graph, directed routes, road-based movement, order events, preparation, outages, feasibility, reward accounting, masked PPO updates, checkpoint stop and resume, baseline evaluation, and Streamlit page navigation.
- `python scripts/check_lab_job.py` exercised a real background CPU training process and a safe stop request.
- `python scripts/check_dashboard_server.py` passed the local Streamlit health check.
- `python -m compileall -q food_delivery_rl scripts tests` passed.
- Four policies each completed a 64-dispatch CPU training smoke run with a rollout of 32 and two PPO epochs per update.

## Controlled comparison

The recorded comparison uses nine schedulers, nine scenarios and two matched test seeds (101 and 102). It contains 162 episode rows and zero recorded invalid assignments. The scenarios include normal and peak demand, preparation delays, traffic disruption, rider shortage, competing urgency, mixed disruption, low demand and unseen demand.

The feasibility audit sampled the hierarchical policy without executing counterfactual invalid actions. Normal demand recorded 21 unmasked invalid choices out of 88 decisions, compared with zero masked invalid choices. Shortage recorded 13 out of 59, compared with zero masked invalid choices. Individual seed results are in the audit CSVs.

The recorded run, plots, metadata, paired tests and training logs are in `examples/hyderabad_smoke`. The original evaluation is in `results/hyderabad_smoke`. The four latest optimizer-bearing checkpoints are in `checkpoints/hyderabad_*.pt`.

These short training runs and two test seeds verify the pipeline. They do not establish policy superiority. For substantive research, train multiple independent seeds for longer, evaluate on more held-out seeds, and report uncertainty and resource costs.

## Scope of verification

The comparison used the deterministic context fallback and simulated traffic. API tests used mocked responses, including malformed output and timeouts. Live API connectivity and CUDA execution were not verified. Automated Streamlit integration and server checks passed. Windows Computer Use ended because it could not verify the browser URL, so a visual browser review was not completed.

The geographic road data and topology come from the bundled OSM extract. All orders, restaurants, riders, operational messages, traffic and preparation times are simulated. See the README for map boundaries, limitations and reproduction commands.
