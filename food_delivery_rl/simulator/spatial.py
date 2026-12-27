"""Distance and path primitives for road and legacy grid simulations."""
from dataclasses import dataclass
from math import hypot

@dataclass(frozen=True)
class SpatialPath:
    points: tuple
    segment_km: tuple

    @property
    def distance(self):
        return sum(self.segment_km)

    def position(self, fraction):
        if len(self.points) < 2 or self.distance <= 1e-12:
            return self.points[-1]
        remaining = max(0.0, min(1.0, fraction)) * self.distance
        for a, b, length in zip(self.points, self.points[1:], self.segment_km):
            if remaining <= length:
                f = remaining / max(length, 1e-12)
                return (a[0]+(b[0]-a[0])*f, a[1]+(b[1]-a[1])*f)
            remaining -= length
        return self.points[-1]

class GridRouter:
    kind = "grid"
    def __init__(self, size=10):
        self.size = size
        self.extent_km = size * 1.41421356

    def path(self, a, b):
        return SpatialPath((tuple(a), tuple(b)), (self.air_distance(a, b),))

    def air_distance(self, a, b):
        return hypot(a[0]-b[0], a[1]-b[1])

    def normalized(self, point):
        return point[0]/self.size, point[1]/self.size

    def sample(self, rng, count):
        return [tuple(rng.uniform(0, self.size, 2)) for _ in range(count)]
