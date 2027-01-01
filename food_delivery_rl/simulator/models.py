"""Domain objects. Coordinates are kilometres and times are minutes."""
from dataclasses import dataclass, field
from math import hypot
from typing import Tuple
from .spatial import SpatialPath

Point = Tuple[float, float]

def distance(a: Point, b: Point) -> float:
    return hypot(a[0] - b[0], a[1] - b[1])

def interpolate(a: Point, b: Point, fraction: float) -> Point:
    f = min(1.0, max(0.0, fraction))
    return (a[0] + f * (b[0] - a[0]), a[1] + f * (b[1] - a[1]))

@dataclass(frozen=True)
class Restaurant:
    id: str
    location: Point

@dataclass
class Order:
    id: str
    restaurant: Restaurant
    customer_id: str
    customer: Point
    arrival: float
    deadline: float
    prep: float
    messages: tuple[str, ...]
    context: object = None
    status: str = "future"
    rider_id: str | None = None
    assigned_at: float | None = None
    picked_at: float | None = None
    completed_at: float | None = None
    unserved_at: float | None = None
    no_feasible_reported: bool = False
    unserved_reason: str | None = None

    @property
    def ready_at(self):
        return self.arrival + self.prep

    def remaining_prep(self, now):
        return max(0.0, self.ready_at - now)

@dataclass
class Rider:
    id: str
    location: Point
    order_id: str | None = None
    state: str = "available"
    available_at: float = 0.0
    offline_until: float = 0.0
    workload: int = 0
    total_distance: float = 0.0
    travel_time: float = 0.0
    history: list[str] = field(default_factory=list)
    route: object = None
    reservation: tuple | None = None
    outage_window: tuple[float, float] | None = None

    @property
    def available(self):
        return self.state == "available"

    def position(self, now):
        if self.route is None:
            return self.location
        r = self.route
        if now < r.pickup_arrival:
            duration = r.pickup_arrival - r.departure
            fraction = (now - r.departure) / max(duration, 1e-9)
            return r.approach_path.position(fraction) if r.approach_path else interpolate(r.origin, r.restaurant, fraction)
        if now < r.pickup:
            return r.restaurant
        duration = r.finish - r.pickup
        fraction = (now - r.pickup) / max(duration, 1e-9)
        return r.delivery_path.position(fraction) if r.delivery_path else interpolate(r.restaurant, r.customer, fraction)

@dataclass(frozen=True)
class Route:
    origin: Point
    restaurant: Point
    customer: Point
    departure: float
    pickup_arrival: float
    pickup: float
    finish: float
    approach_distance: float
    delivery_distance: float
    approach_path: SpatialPath | None = None
    delivery_path: SpatialPath | None = None

    @property
    def distance(self):
        return self.approach_distance + self.delivery_distance

    @property
    def travel_time(self):
        return self.pickup_arrival - self.departure + self.finish - self.pickup
