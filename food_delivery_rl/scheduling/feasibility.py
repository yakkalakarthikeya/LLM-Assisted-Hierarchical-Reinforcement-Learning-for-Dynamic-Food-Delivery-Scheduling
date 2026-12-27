"""Pairwise feasibility with a bounded lateness allowance. No global matching."""
from dataclasses import dataclass
import numpy as np
from ..simulator.models import Route
from ..simulator.spatial import GridRouter
from ..simulator.traffic import travel_minutes

@dataclass(frozen=True)
class PairEstimate:
    route: Route | None
    feasible: bool

class FeasibilityEngine:
    def __init__(self, config, router=None):
        self.config = config
        self.router = router or GridRouter(config.city_size)

    def estimate(self, order, rider, now):
        if order.status != "pending" or not rider.available:
            return PairEstimate(None, False)
        return self.project(order, rider.location, now)

    def project(self, order, origin, departure):
        approach_path = self.router.path(origin, order.restaurant.location)
        delivery_path = self.router.path(order.restaurant.location, order.customer)
        approach, delivery = approach_path.distance, delivery_path.distance
        arrival = departure + travel_minutes(approach, departure, self.config)
        pickup = max(arrival, order.ready_at)
        finish = pickup + travel_minutes(delivery, pickup, self.config)
        route = Route(origin, order.restaurant.location, order.customer, departure, arrival,
                      pickup, finish, approach, delivery, approach_path, delivery_path)
        feasible = finish <= order.deadline + self.config.max_lateness + 1e-8
        return PairEstimate(route, feasible)

    def matrix(self, orders, riders, now):
        return np.array([[self.estimate(o, r, now).feasible for r in riders]
                         for o in orders], dtype=bool).reshape(len(orders), len(riders))
