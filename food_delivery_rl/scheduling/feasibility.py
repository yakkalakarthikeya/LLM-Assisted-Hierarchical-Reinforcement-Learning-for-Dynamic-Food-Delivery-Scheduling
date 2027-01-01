"""Feasible pickup plans from each rider's next departure point."""
from dataclasses import dataclass
from math import isfinite
import numpy as np
from ..simulator.models import Route
from ..simulator.spatial import GridRouter
from ..simulator.traffic import travel_minutes

@dataclass(frozen=True)
class PairEstimate:
    route: Route | None
    feasible: bool
    reason: str | None = None
    reserved: bool = False

class FeasibilityEngine:
    def __init__(self, config, router=None):
        self.config = config
        self.router = router or GridRouter(config.city_size)

    def estimate(self, order, rider, now):
        if order.status != "pending":
            return PairEstimate(None, False, "Order unavailable")
        if rider.reservation is not None:
            return PairEstimate(None, False, "Next trip already reserved")
        if rider.state == "offline":
            return PairEstimate(None, False, "Offline")
        if rider.available and rider.order_id is None:
            return self.project(order, rider.location, now, rider=rider)
        if rider.route is None:
            return PairEstimate(None, False, "Current trip unavailable")
        return self.project(order, rider.route.customer, self.available_at(rider, now),
                            rider=rider, reserved=True)

    @staticmethod
    def available_at(rider, now):
        route = rider.reservation[1] if rider.reservation else rider.route
        time = max(now, route.finish if route else rider.available_at)
        if rider.outage_window and rider.outage_window[0] <= time < rider.outage_window[1]:
            return rider.outage_window[1]
        return time

    def project(self, order, origin, departure, rider=None, *, reserved=False):
        approach_path = self.router.path(origin, order.restaurant.location)
        delivery_path = self.router.path(order.restaurant.location, order.customer)
        approach, delivery = approach_path.distance, delivery_path.distance
        if not isfinite(approach + delivery):
            return PairEstimate(None, False, "Unreachable route", reserved)
        arrival = departure + travel_minutes(approach, departure, self.config)
        pickup = max(arrival, order.ready_at)
        finish = pickup + travel_minutes(delivery, pickup, self.config)
        route = Route(origin, order.restaurant.location, order.customer, departure, arrival,
                      pickup, finish, approach, delivery, approach_path, delivery_path)
        reason = None
        if (rider is not None and self.config.max_rider_trips is not None
                and rider.workload >= self.config.max_rider_trips):
            reason = "Rider trip limit"
        elif self.config.max_pickup_km is not None and approach > self.config.max_pickup_km:
            reason = "Pickup distance limit"
        return PairEstimate(route, reason is None, reason, reserved)

    def candidates(self, order, riders, now):
        estimates = [self.estimate(order, rider, now) for rider in riders]
        idle_pickup = min((p.route.pickup for p in estimates if p.feasible and not p.reserved),
                          default=float("inf"))
        faster_reservation = any(p.feasible and p.reserved and p.route.pickup < idle_pickup - 1e-8
                                 for p in estimates)
        for index, plan in enumerate(estimates):
            if not plan.feasible:
                continue
            if plan.reserved and plan.route.pickup >= idle_pickup - 1e-8:
                reason = "An idle rider can pick up sooner or at the same time"
            elif not plan.reserved and faster_reservation:
                reason = "A rider finishing a trip can pick up sooner"
            else:
                continue
            estimates[index] = PairEstimate(plan.route, False, reason, plan.reserved)
        return estimates

    def matrix(self, orders, riders, now):
        return np.array([[p.feasible for p in self.candidates(o, riders, now)]
                         for o in orders], dtype=bool).reshape(len(orders), len(riders))
