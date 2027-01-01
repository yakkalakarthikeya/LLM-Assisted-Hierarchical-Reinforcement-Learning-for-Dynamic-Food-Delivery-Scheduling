"""Variable-size candidate observations with explicit feasibility masks."""
from dataclasses import dataclass
from collections import Counter
import numpy as np
from ..simulator.traffic import traffic_factor

ORDER_NAMES = ("age", "deadline_remaining", "prep_remaining", "ready", "age_fraction",
               "best_eta", "worst_eta", "best_slack", "feasible_fraction", "conflict",
               "restaurant_customer_distance", "restaurant_load", "delay_risk",
               "pickup_disruption", "exception", "confidence")
GLOBAL_NAMES = ("elapsed", "queue", "busy_fraction", "completed_fraction", "unserved_fraction", "traffic")
RIDER_NAMES = ("x", "y", "available", "busy_remaining", "workload", "approach_time",
               "pickup_wait", "delivery_time", "eta", "slack", "distance", "feasible",
               "commitment", "distance_to_restaurant", "time_until_pickup", "reservation_slot_used")
STATE_VERSION = 3
ORDER_DIM = len(ORDER_NAMES)
GLOBAL_DIM = len(GLOBAL_NAMES)
RIDER_DIM = len(RIDER_NAMES)
ORDER_INPUT = ORDER_DIM + GLOBAL_DIM
RIDER_INPUT = ORDER_DIM + GLOBAL_DIM + RIDER_DIM

def clip(x, lo=0.0, hi=2.0):
    return float(np.clip(x, lo, hi))

@dataclass
class Observation:
    orders: list
    riders: list
    mask: np.ndarray
    order_features: np.ndarray
    rider_features: np.ndarray
    global_features: np.ndarray

    @property
    def order_mask(self):
        return self.mask.any(axis=1)

    def order_input(self):
        return np.concatenate([self.order_features, np.broadcast_to(self.global_features, (len(self.orders), GLOBAL_DIM))], axis=1).astype(np.float32)

    def rider_input(self, index):
        prefix = np.concatenate([self.order_features[index], self.global_features])
        return np.concatenate([np.broadcast_to(prefix, (len(self.riders), len(prefix))),
                               self.rider_features[index]], axis=1).astype(np.float32)

    def pair_input(self):
        n, m = self.mask.shape
        order = np.broadcast_to(self.order_input()[:, None, :], (n, m, ORDER_INPUT))
        return np.concatenate([order, self.rider_features], axis=2).reshape(n*m, RIDER_INPUT).astype(np.float32)

class StateBuilder:
    def __init__(self, include_context=True, include_scarcity=True):
        self.include_context = include_context
        self.include_scarcity = include_scarcity

    def build(self, env):
        orders, riders = env.pending, env.riders
        n, m = len(orders), len(riders)
        s, now = env.config.simulation, env.now
        estimates = [env.engine.candidates(order, riders, now) for order in orders]
        mask = np.array([[p.feasible for p in row] for row in estimates], dtype=bool).reshape(n, m)
        glob = np.array([
            clip(now / s.arrival_horizon), clip(n / max(1, m)),
            sum(not r.available for r in riders) / max(1, m),
            sum(o.status == "completed" for o in env.orders) / s.orders,
            sum(o.status == "unserved" for o in env.orders) / s.orders,
            clip(traffic_factor(s, now) / 3)
        ], dtype=np.float32)
        of = np.zeros((n, ORDER_DIM), dtype=np.float32)
        rf = np.zeros((n, m, RIDER_DIM), dtype=np.float32)
        diag = max(1.0, env.router.extent_km)
        mean_workload = max(1.0, sum(r.workload for r in riders) / max(1, m))
        rider_positions = [(r.position(now), env.projected_available_at(r)) for r in riders]
        overlap = (mask @ mask.T).sum(axis=1) - mask.any(axis=1)
        restaurant_load = Counter(o.restaurant.id for o in env.orders
                                  if o.status in ("pending", "reserved", "assigned"))
        for i, order in enumerate(orders):
            feasible_etas = []
            for j, (rider, estimate) in enumerate(zip(riders, estimates[i])):
                route = estimate.route
                approach = route.pickup_arrival - route.departure if route else 0.0
                wait = route.pickup - route.pickup_arrival if route else 0.0
                delivery = route.finish - route.pickup if route else 0.0
                finish = route.finish if route else now
                if mask[i, j]:
                    feasible_etas.append(finish - now)
                pos, available_at = rider_positions[j]
                x, y = env.router.normalized(pos)
                rf[i, j] = [clip(x), clip(y), float(rider.available),
                            clip(max(0, available_at-now)/60), clip(rider.workload / mean_workload),
                            clip(approach/60), clip(wait/60), clip(delivery/60), clip((finish-now)/60),
                            clip((order.deadline-finish)/60, -2, 2), clip(route.distance/(2*diag)) if route else 0,
                            float(mask[i,j]), float(rider.order_id is not None),
                            clip(env.router.air_distance(route.origin if route else pos, order.restaurant.location)/diag),
                            clip((route.pickup-now)/60) if route else 0, float(rider.reservation is not None)]
            age = now - order.arrival
            context = order.context.features() if self.include_context and order.context else [0.0]*4
            best = min(feasible_etas, default=120.0)
            worst = max(feasible_etas, default=120.0)
            of[i] = [clip(age/30), clip((order.deadline-now)/60, -2, 2),
                     clip(order.remaining_prep(now)/30), float(now >= order.ready_at),
                     clip(age/max(1, order.deadline-order.arrival)),
                     clip(best/60), clip(worst/60), clip((order.deadline-now-best)/60, -2, 2),
                     mask[i].sum()/max(1,m), overlap[i]/max(1,n-1),
                     clip(env.router.path(order.restaurant.location, order.customer).distance/diag),
                     clip(restaurant_load[order.restaurant.id]/max(1,m)), *context]
        if not self.include_scarcity:
            of[:, [ORDER_NAMES.index("feasible_fraction"), ORDER_NAMES.index("conflict")]] = 0
            glob[[GLOBAL_NAMES.index("queue"), GLOBAL_NAMES.index("busy_fraction")]] = 0
        return Observation(orders, riders, mask, of, rf, glob)
