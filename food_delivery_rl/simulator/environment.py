"""Continuous-time, event-driven dispatch simulator."""
from .generator import generate
from .events import EventQueue
from .reward import RewardLedger
from ..scheduling.feasibility import FeasibilityEngine
from ..llm.interpreter import ContextInterpreter
from .spatial import GridRouter

class InvalidAssignment(ValueError):
    pass

class DeliveryEnvironment:
    def __init__(self, config, seed=0):
        self.config = config
        if config.simulation.network == "hyderabad":
            from ..city_map.network import cached_network
            self.router = cached_network(config.simulation.map_path)
        else:
            self.router = GridRouter(config.simulation.city_size)
        self.engine = FeasibilityEngine(config.simulation, self.router)
        self.reset(seed)

    def reset(self, seed=0):
        self.seed = seed
        self.restaurants, self.riders, self.orders = generate(self.config.simulation, seed, self.router)
        self.initial_locations = {r.id: r.location for r in self.riders}
        self.order_by_id = {o.id: o for o in self.orders}
        self.rider_by_id = {r.id: r for r in self.riders}
        self.events = EventQueue()
        self.reward = RewardLedger(self.config.reward)
        self.interpreter = ContextInterpreter(self.config.llm)
        self.now = 0.0
        self.done = False
        self.decisions = []
        self.event_log = []
        self.invalid_assignments = 0
        self.terminal_count = 0
        for o in self.orders:
            self.events.push(o.arrival, "arrival", o.id)
            self.events.push(o.ready_at, "ready", o.id)
            self.events.push(o.deadline, "deadline", o.id)
        for time in (self.config.simulation.traffic_start, self.config.simulation.traffic_end):
            if time > 0:
                self.events.push(time, "traffic_change", "traffic")
        s = self.config.simulation
        self.outage_windows = {}
        if s.outage_riders:
            for rider in self.riders[-s.outage_riders:]:
                end = s.outage_start + s.outage_duration
                self.outage_windows[rider.id] = (s.outage_start, end)
                rider.outage_window = self.outage_windows[rider.id]
                self.events.push(s.outage_start, "rider_offline", rider.id)
                self.events.push(end, "rider_online", rider.id)
        self.advance_to_decision()
        return self

    @property
    def pending(self):
        return [o for o in self.orders if o.status == "pending"]

    def feasibility(self):
        orders = self.pending
        mask = self.engine.matrix(orders, self.riders, self.now)
        for order, row in zip(orders, mask):
            if not row.any() and not order.no_feasible_reported:
                order.no_feasible_reported = True
                self.event_log.append((self.now, "no_feasible", order.id))
        return orders, mask

    def projected_available_at(self, rider):
        return self.engine.available_at(rider, self.now)

    def _start_trip(self, order, rider, route):
        order.status = "assigned"
        rider.state = "to_pickup"
        rider.order_id = order.id
        rider.route = route
        rider.available_at = route.finish
        self.events.push(route.pickup_arrival, "at_restaurant", order.id)
        self.events.push(route.pickup, "pickup", order.id)
        self.events.push(route.finish, "delivery", order.id)

    def _advance(self, time):
        self.reward.elapsed(self.orders, self.now, time)
        self.now = time

    def _handle(self, kind, identifier):
        if kind == "arrival":
            order = self.order_by_id[identifier]
            order.status = "pending"
            order.context = self.interpreter.interpret(order.id, order.messages)
        elif kind == "at_restaurant":
            order = self.order_by_id[identifier]
            self.rider_by_id[order.rider_id].state = "waiting_pickup"
        elif kind == "pickup":
            order = self.order_by_id[identifier]
            order.status = "picked_up"
            order.picked_at = self.now
            self.rider_by_id[order.rider_id].state = "delivering"
            self.reward.pickup()
        elif kind == "delivery":
            order = self.order_by_id[identifier]
            rider = self.rider_by_id[order.rider_id]
            order.status = "completed"
            order.completed_at = self.now
            rider.location = order.customer
            rider.state = "offline" if rider.offline_until > self.now else "available"
            rider.available_at = rider.offline_until if rider.state == "offline" else self.now
            rider.order_id = None
            rider.route = None
            rider.history.append(order.id)
            self.terminal_count += 1
            self.reward.delivery(order, self.now)
        elif kind == "start_reserved":
            rider = self.rider_by_id[identifier]
            order_id, route = rider.reservation
            rider.reservation = None
            self._start_trip(self.order_by_id[order_id], rider, route)
            identifier = f"{rider.id} → {order_id}"
        elif kind == "deadline":
            order = self.order_by_id[identifier]
            if order.status in ("completed", "unserved"):
                return
        elif kind in ("ready", "traffic_change"):
            pass
        elif kind == "rider_offline":
            rider = self.rider_by_id[identifier]
            rider.offline_until = self.outage_windows[identifier][1]
            if rider.available:
                rider.state = "offline"
                rider.available_at = rider.offline_until
        elif kind == "rider_online":
            rider = self.rider_by_id[identifier]
            rider.offline_until = 0.0
            if rider.state == "offline":
                rider.state = "available"
                rider.available_at = self.now
        self.event_log.append((self.now, kind, identifier))

    def _process_current(self):
        while self.events and self.events.peek_time() <= self.now + 1e-9:
            time, kind, identifier = self.events.pop()
            self._advance(max(self.now, time))
            self._handle(kind, identifier)

    def advance_to_decision(self):
        while True:
            self._process_current()
            if self.terminal_count == len(self.orders):
                if not self.done:
                    self.reward.finish(self.riders)
                    self.done = True
                return
            _, mask = self.feasibility()
            if mask.any():
                return
            if not self.events:
                # No future arrivals or rider movement can open a route now.
                for order in self.pending:
                    order.status = "unserved"
                    order.unserved_at = self.now
                    order.unserved_reason = "no_feasible_rider"
                    self.terminal_count += 1
                    self.reward.unserved()
                    self.event_log.append((self.now, "unserved", order.id))
                if self.terminal_count != len(self.orders):
                    raise RuntimeError("Event queue exhausted with a committed trip unfinished")
                continue
            next_time = self.events.peek_time()
            if self.pending:
                next_time = min(next_time, self.now + self.config.simulation.recheck_interval)
            self._advance(next_time)

    def assign(self, order_id, rider_id, details=None):
        before = self.reward.total
        before_terms = dict(self.reward.terms)
        order = self.order_by_id.get(order_id)
        rider = self.rider_by_id.get(rider_id)
        estimate = None
        if order and rider:
            index = self.riders.index(rider)
            estimate = self.engine.candidates(order, self.riders, self.now)[index]
        if self.done or not estimate or not estimate.feasible:
            self.invalid_assignments += 1
            self.reward.invalid()
            raise InvalidAssignment(f"Infeasible assignment {order_id} / {rider_id} at {self.now:.2f}")
        route = estimate.route
        order.rider_id = rider.id
        order.assigned_at = self.now
        if estimate.reserved:
            order.status = "reserved"
            rider.reservation = (order.id, route)
            self.events.push(route.departure, "start_reserved", rider.id)
        else:
            self._start_trip(order, rider, route)
        rider.workload += 1
        rider.total_distance += route.distance
        rider.travel_time += route.travel_time
        self.reward.assignment(route)
        self.decisions.append(dict(time=self.now, order=order.id, rider=rider.id,
                                   finish=route.finish, distance=route.distance, route=route,
                                   reserved=estimate.reserved, details=details or {}))
        inspection = (details or {}).get("inspection")
        if inspection:
            source = "PPO" if inspection.get("scheduler") == "LearnedScheduler" else "Baseline"
            self.event_log.append((self.now, "order_selected", f"{order.id} · {source}"))
            self.event_log.append((self.now, "rider_assigned", f"{rider.id} → {order.id} · {source}"))
        kind = "reservation" if estimate.reserved else "dispatch"
        self.event_log.append((self.now, kind, f"{order.id} → {rider.id}"))
        self.advance_to_decision()
        reward = self.reward.total - before
        self.decisions[-1]["reward"] = reward
        self.decisions[-1]["cumulative_reward"] = self.reward.total
        self.decisions[-1]["reward_end_time"] = self.now
        self.decisions[-1]["reward_components"] = {
            key: value - before_terms.get(key, 0.0) for key, value in self.reward.terms.items()
            if abs(value - before_terms.get(key, 0.0)) > 1e-10
        }
        return reward
