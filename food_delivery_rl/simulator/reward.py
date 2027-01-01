"""Additive reward ledger. Every term is charged once at its documented event."""
from collections import defaultdict
import numpy as np

class RewardLedger:
    def __init__(self, config):
        self.config = config
        self.terms = defaultdict(float)

    @property
    def total(self):
        return sum(self.terms.values())

    def elapsed(self, orders, start, end):
        if end <= start:
            return
        c = self.config
        for order in orders:
            if order.status not in ("pending", "reserved", "assigned", "picked_up"):
                continue
            dt = end - start
            self.terms["delivery_time"] -= c.delivery_time * dt / c.time_scale
            if order.status in ("pending", "reserved"):
                self.terms["queue_wait"] -= c.queue_wait * dt / c.time_scale
            late_dt = max(0.0, end - max(start, order.deadline))
            self.terms["lateness"] -= c.lateness * late_dt / c.time_scale

    def assignment(self, route):
        self.terms["travel"] -= self.config.travel * route.distance / self.config.distance_scale

    def pickup(self):
        # Pickup changes the time accrual state and has no lump-sum reward.
        pass

    def delivery(self, order, now):
        if now > order.deadline:
            self.terms["late_delivery"] -= self.config.late_delivery

    def unserved(self):
        self.terms["unserved"] -= self.config.unserved

    def invalid(self):
        self.terms["invalid"] -= self.config.invalid

    def finish(self, riders):
        counts = np.array([r.workload for r in riders], dtype=float)
        imbalance = float(counts.std() / max(1.0, counts.mean())) if len(counts) else 0.0
        self.terms["imbalance"] -= self.config.imbalance * imbalance
