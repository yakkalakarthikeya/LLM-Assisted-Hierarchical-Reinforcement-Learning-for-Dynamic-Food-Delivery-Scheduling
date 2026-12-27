# Dispatch Lab · Hyderabad

**LLM-Assisted Hierarchical Reinforcement Learning for Dynamic Order Dispatch and Rider Assignment in Urban Food Delivery Systems**

A local, CPU-compatible research simulator and operations workspace. The default simulation uses the cached OpenStreetMap road network around HITEC City and Madhapur, Hyderabad. Two trainable masked PPO actors select an order and a feasible rider. The language model interprets operational text and never selects the dispatch.

## Start on Windows 11

Use 64-bit Python 3.11 or another version supported by your PyTorch installation. From PowerShell in the project directory run

~~~powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe scripts/launch_dashboard.py
~~~

The commands below use `python` for the environment's interpreter. CPU is the default in the lab. For NVIDIA acceleration, install a compatible CUDA-enabled PyTorch build using the official PyTorch installation instructions, then install the project dependencies. Check availability with

~~~powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
~~~

## Map setup and geography

The repository includes `data/hyderabad/hitec_madhapur.osm.json` and its metadata file. The bounded extract covers 17.425–17.465° N and 78.345–78.395° E. It represents the routable connected component of the selected HITEC City–Madhapur area, including portions of nearby neighborhoods. It does not cover all of Hyderabad.

The map contains real OSM road geometry. NetworkX builds a directed graph from OSM ways, filters explicit private or prohibited access, and respects common one-way tags. The largest strongly connected component supplies reachable locations. Restaurants, customers and riders are synthetic entities sampled at graph nodes. Their locations do not represent verified businesses.

The map is rendered locally from cached vector roads. It supports pan, zoom, layers, route highlighting and animated rider movement. It needs no map tiles or internet after installation. The map attribution links to [OpenStreetMap copyright](https://www.openstreetmap.org/copyright). The data is available under the ODbL. See the [Overpass QL documentation](https://wiki.openstreetmap.org/wiki/OverpassQL) for the extract format.

To download a missing cache or intentionally refresh it

~~~powershell
python -m food_delivery_rl.city_map.download
python -m food_delivery_rl.city_map.download --refresh
~~~

The downloader uses Overpass and records the query, bounds, download time and OSM data timestamp in the adjacent metadata file. A failed download leaves the existing extract in place. An alternative compatible endpoint can be supplied with `--endpoint`. Keep the JSON and metadata together. Set `simulation.map_path` to use another compatible extract. The service needs internet for downloads only. The [OSM tile policy](https://operations.osmfoundation.org/policies/tiles/) prohibits bulk tile downloads, so this app renders the road data itself.

## Architecture

~~~text
Cached OSM graph ──> directed shortest-path router
                            |
Seeded orders, riders ──> event-driven simulator
                            |
Operational messages ──> validated context interpreter
                            |
             numerical state + context + feasibility mask
                            |
                  PPO order actor
                            |
               PPO conditional rider actor
                            |
               road-route execution + reward ledger
                            |
                 joint PPO training / evaluation
                            |
               local operations and research workspace
~~~

The simulator, CLI, dashboard and training use the same route estimator and state builder. A single joint likelihood ratio trains both actors with a shared critic. The single-pair PPO and numerical-only and no-scarcity variants remain available. Legacy grid simulations are available through `simulation.network: grid` for regression work. Grid checkpoints cannot be used with the Hyderabad map.

## Simulation and feasibility

All times are in minutes and distances in kilometres. Shortest paths use directed OSM edges and haversine edge lengths. Paths are cached in memory. Travel time is path length divided by the configured base speed, multiplied by the simulated traffic factor at each leg's departure. No live Hyderabad traffic feed is connected.

Pickup occurs at the later of food readiness and rider arrival. A rider follows the approach path, waits when necessary, then follows the delivery path. The rider becomes available at the customer location. A busy rider cannot receive a second assignment. The event queue handles arrivals, readiness, restaurant arrival, pickup, delivery, deadlines, expiry, traffic changes and rider outages.

A pair is feasible when the order is pending, the rider is available and the predicted finish is within the deadline plus `max_lateness`. A zero allowance enforces strict deadlines. If no pair is feasible, the simulator advances to the next event or recheck interval. Unserved orders record whether no feasible rider was observed, the policy did not select a feasible order, or the episode closed. These are operational diagnostics, not causal attributions.

The optional `episode_duration` closes the pending queue after the arrival horizon and permits committed trips to finish. The default drains orders to completion or expiry. The simulator does not batch, cancel or preempt committed trips.

## LLM context

The default `fallback` mode is a deterministic keyword interpreter. It is clearly labelled as a mock in the inspector. `neutral` disables context. `api` uses an OpenAI-compatible chat-completions endpoint, validates the JSON schema and caches successful responses. Timeouts and invalid responses fall back to the mock and are recorded. The inspector exposes the request, parsed fields, validation status and latency in its developer section.

Fields include contextual urgency, delay risk, pickup or restaurant congestion, exception flag, confidence and a short summary. The policy receives normalized scores. The model cannot supply actual road distances, deadlines, rider locations or preparation times.

To enable an API, set the `llm` section of `config/default_config.yaml` to the values in `config/llm_config.yaml`, or pass that configuration to the CLI. Set the key in the current shell

~~~powershell
$env:OPENAI_API_KEY = "your-key"
python -m food_delivery_rl.cli train --config config/llm_config.yaml --mode hierarchical --steps 2048
~~~

API requests may incur charges. Configure the endpoint, model, timeout and input/output prices per million tokens. Zero prices mean cost is unconfigured. Cached responses do not incur new API calls. Keep keys out of project files. A compatible local endpoint can use a dummy key if the server accepts one.

## Operations workspace

~~~powershell
python scripts/launch_dashboard.py
~~~

- **Live city simulation** provides start, pause, resume and reset controls, speed selection, KPI cards, an interactive road map, event stream and filterable orders. Select an order to highlight its route.
- **AI decision inspector** shows the recorded context source, validation, candidate masks, selected actions, actual policy probabilities when available, predicted and actual completion, and transition reward components. Probabilities do not establish causal explanations.
- **RL training lab** starts local background training, stops it at a safe checkpoint, resumes from an optimizer-bearing checkpoint, loads models for live use and copies checkpoints. It displays real update and episode logs. Both hierarchical actors share each PPO update.
- **Research evaluation** runs background comparisons on matched seeds, supports custom operating conditions, displays recorded charts and confidence intervals, and exports CSV and a Markdown report. Results from legacy grid runs are excluded.

Training and evaluation jobs save their configuration and process log under `logs/jobs`. The local process continues if you navigate between pages. If the browser session is lost, the training job's `.stop` file can be created at the path shown by the job configuration directory to request a safe stop. Checkpoint writes are atomic.

## Train and resume

~~~powershell
python -m food_delivery_rl.cli train --mode hierarchical --steps 2048 --device cpu --output checkpoints/hyderabad_hierarchical.pt
python -m food_delivery_rl.cli train --mode numeric --steps 2048 --device cpu --output checkpoints/hyderabad_numeric.pt
python -m food_delivery_rl.cli train --mode single --steps 2048 --device cpu --output checkpoints/hyderabad_single.pt
python -m food_delivery_rl.cli train --mode no_scarcity --steps 2048 --device cpu --output checkpoints/hyderabad_no_scarcity.pt
~~~

For a short smoke run use `--steps 64 --rollout 32 --epochs 2 --validate-every 0`. Training uses dispatch steps, not episodes. The latest checkpoint contains optimizer state, and a separate best checkpoint is saved on validation improvement. Resume with the same mode and configuration

~~~powershell
python -m food_delivery_rl.cli train --mode hierarchical --steps 256 --resume checkpoints/hyderabad_hierarchical.pt --output checkpoints/hyderabad_resumed.pt
~~~

Resume starts a fresh episode with a new seed and restores the optimizer. It does not restore an in-progress simulator state or an exact random-number stream. The training seed defaults to 0. Training episodes start at seed 1000 and validation uses seed 500000. Test seeds are separate. Configure the seed, rollout, learning rate and other PPO settings in YAML.

## Evaluate and export charts

Conventional baselines run without checkpoints

~~~powershell
python -m food_delivery_rl.cli baselines --scenario all --seeds 101 102 103 --algorithms fcfs edf fixed greedy matching --output results/baselines
~~~

Compare trained models on the same scenarios and seeds

~~~powershell
python -m food_delivery_rl.cli evaluate --scenario all --seeds 101 102 103 --algorithms fcfs edf fixed greedy matching single numeric hierarchical no_scarcity --checkpoint single=checkpoints/hyderabad_single.pt --checkpoint numeric=checkpoints/hyderabad_numeric.pt --checkpoint hierarchical=checkpoints/hyderabad_hierarchical.pt --checkpoint no_scarcity=checkpoints/hyderabad_no_scarcity.pt --output results/comparison
python -m food_delivery_rl.visualization.plots results/comparison/summary.csv
python scripts/audit_masks.py --checkpoint checkpoints/hyderabad_hierarchical.pt --scenario normal --seeds 101 102 103
~~~

The output includes episode CSV, summary CSV, paired tests, configuration metadata and five plots. Summary intervals use seed-level t intervals. Paired tests compare delivery time, unserved count, late percentage and reward, with Holm correction per metric. The mask audit compares masked actions with counterfactual unmasked greedy choices without executing invalid actions. Small samples are exploratory.

The scenarios are low, normal, peak, preparation delay, traffic disruption, rider shortage, urgency competition, mixed disruption and unseen demand. Use `--scenarios normal peak mixed` to select a subset. Named scenarios override corresponding simulation fields. For fully custom settings set `simulation.scenario: custom` in a YAML file and pass `--scenario custom`.

## Policy and reward details

The order actor observes age, deadline slack, preparation, feasible rider counts, resource overlap, restaurant workload, estimated route times and context. Age relative to the deadline window represents neglect risk. The rider actor receives the selected order plus rider position, workload, availability, projected travel and completion features. Variable-size candidate sets are scored with masked pooling. Only valid actions are sampled.

The shared reward charges active order time, queue waiting, lateness, travel distance and unserved orders. Customer sensitivity affects waiting and lateness costs. A terminal term penalizes workload imbalance. Invalid actions are rejected and penalized. Each transition records the component changes for inspection. PPO uses clipped joint likelihood ratios, GAE, value loss, entropy and gradient clipping. Training rewards are normalized by order count. The ledger remains in original units.

The matching baseline uses a rolling Hungarian assignment over idle riders and riders expected to become available within the lookahead. It commits only a currently feasible edge, then replans. It does not know future arrivals or solve multi-stop routing.

## Evidence and limitations

See `docs/verification.md` for executed checks and `examples/hyderabad_smoke` for preserved results when available. The previous grid experiment remains in `examples/smoke` as a legacy comparison. Grid checkpoints must be retrained for the road network.

Road geometry and topology come from OSM. Orders, restaurants, customer sensitivity, operational text, traffic, preparation times, rider availability and rewards are simulated. Road access tags are incomplete, turn restrictions are not modeled, and leg speeds are simplified. Map nodes may represent roadside positions rather than actual restaurant entrances. There is no live traffic feed or verified business directory.

The synthetic text signal is correlated with hidden customer delay sensitivity. It is useful for controlled ablations, but it cannot establish real-world LLM benefit. Short smoke training cannot establish policy superiority. A research study needs longer training, multiple independent training seeds, more test seeds and calibrated operational data.

## Project layout

- `city_map` downloads and routes the cached road graph.
- `simulator` contains events, domain objects, traffic and reward accounting.
- `scheduling` contains feasibility and policy observations.
- `llm` contains context validation, caching and fallback.
- `agents` contains masked policies and PPO updates.
- `baselines` contains conventional schedulers.
- `training` contains jobs, checkpoints, evaluation and statistics.
- `visualization` contains the four workspace pages, map renderer and plots.
- `tests` exercises the simulator, real road graph, training and UI.
# LLM-Assisted-Hierarchical-Reinforcement-Learning-for-Dynamic-Food-Delivery-Scheduling
