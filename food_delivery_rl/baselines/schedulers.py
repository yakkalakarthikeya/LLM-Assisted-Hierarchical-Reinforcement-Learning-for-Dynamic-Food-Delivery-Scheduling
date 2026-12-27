"""Independent dispatch heuristics and a rolling, cardinality-first assignment."""
import numpy as np
from scipy.optimize import linear_sum_assignment

BASELINES = ("fcfs", "edf", "fixed", "greedy", "matching")

def immediate_cost(order, route, now):
    return ((route.finish - now) / 30 + route.distance / 10
            + 2 * max(0, route.finish - order.deadline) / 30)

class BaselineScheduler:
    def __init__(self, name):
        if name not in BASELINES:
            raise ValueError(f"Unknown baseline {name}")
        self.name = name

    def choose(self, env):
        orders, mask = env.feasibility()
        if not mask.any():
            raise ValueError("No feasible pair")
        pairs = [(int(i), int(j)) for i, j in zip(*np.where(mask))]
        routes = {(i, j): env.engine.estimate(orders[i], env.riders[j], env.now).route for i, j in pairs}
        if self.name in ("fcfs", "edf", "fixed"):
            candidates = [i for i in range(len(orders)) if mask[i].any()]
            if self.name == "fcfs":
                i = min(candidates, key=lambda k: (orders[k].arrival, orders[k].id))
            elif self.name == "edf":
                i = min(candidates, key=lambda k: (orders[k].deadline, orders[k].arrival))
            else:
                def priority(k):
                    o = orders[k]
                    urgency = o.context.contextual_urgency if o.context else 0
                    return (urgency + (env.now-o.arrival)/60 - (o.deadline-env.now)/60, -o.arrival)
                i = max(candidates, key=priority)
            j = min((j for j in range(len(env.riders)) if mask[i, j]),
                    key=lambda j: (routes[i, j].finish if self.name != "fixed" else routes[i, j].approach_distance,
                                   env.riders[j].id))
            return orders[i].id, env.riders[j].id, {"method": self.name}
        costs = {(i, j): immediate_cost(orders[i], routes[i, j], env.now) for i, j in pairs}
        if self.name == "greedy":
            i, j = min(pairs, key=lambda p: (costs[p], orders[p[0]].id, env.riders[p[1]].id))
        else:
            n, m = mask.shape
            planning_costs = dict(costs)
            horizon = env.config.simulation.matching_lookahead
            for j, rider in enumerate(env.riders):
                if rider.available:
                    continue
                departure = env.projected_available_at(rider)
                if departure > env.now + horizon:
                    continue
                origin = rider.route.customer if rider.route else rider.location
                for i, order in enumerate(orders):
                    projected = env.engine.project(order, origin, departure)
                    if projected.feasible:
                        planning_costs[i, j] = immediate_cost(order, projected.route, env.now)
            # Dummy columns allow unassigned orders. A sufficiently large penalty makes
            # cardinality lexicographically more important than the sum of real costs.
            scale = (max(planning_costs.values(), default=1) + 1) * (n + 1)
            matrix = np.full((n, m+n), 2 * scale, dtype=float)
            matrix[:, m:] = scale
            for (a, b), cost in planning_costs.items():
                matrix[a, b] = cost
            rows, cols = linear_sum_assignment(matrix)
            chosen = [(int(a), int(b)) for a, b in zip(rows, cols) if b < m and (a, b) in costs]
            # Future edges are proposals only. If the plan has no immediate edge,
            # commit the best currently feasible pair so dispatch can progress.
            if chosen:
                i, j = min(chosen, key=lambda p: (orders[p[0]].deadline, costs[p]))
            else:
                i, j = min(pairs, key=lambda p: costs[p])
        return orders[i].id, env.riders[j].id, {"method": self.name, "immediate_cost": costs[i, j]}
