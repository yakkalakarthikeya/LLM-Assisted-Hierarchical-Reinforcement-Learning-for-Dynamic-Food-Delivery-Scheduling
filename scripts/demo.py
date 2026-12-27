"""Print a real seeded scheduling trace, including feasible alternatives."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from food_delivery_rl.config import load_config, SCENARIOS
from food_delivery_rl.simulator.environment import DeliveryEnvironment
from food_delivery_rl.baselines import BaselineScheduler
from food_delivery_rl.training.metrics import episode_metrics

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenario", choices=SCENARIOS, default="normal")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--limit", type=int, default=5)
    args = parser.parse_args()
    env = DeliveryEnvironment(load_config(scenario=args.scenario), args.seed)
    scheduler = BaselineScheduler("matching")
    count = 0
    while not env.done and count < args.limit:
        orders, mask = env.feasibility()
        order, rider, details = scheduler.choose(env)
        i = next(i for i, o in enumerate(orders) if o.id == order)
        r = env.rider_by_id[rider]
        route = env.engine.estimate(orders[i], r, env.now).route
        print(f"t={env.now:.1f} {order} -> {rider} | feasible riders={int(mask[i].sum())} "
              f"| approach={route.pickup_arrival-route.departure:.1f} min "
              f"| pickup wait={route.pickup-route.pickup_arrival:.1f} min "
              f"| finish={route.finish:.1f} | source={orders[i].context.source}")
        env.assign(order, rider, details)
        count += 1
    print(f"Episode complete: {env.done}")

if __name__ == "__main__":
    main()
