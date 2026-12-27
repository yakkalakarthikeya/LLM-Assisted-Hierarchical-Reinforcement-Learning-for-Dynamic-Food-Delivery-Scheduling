"""Stable event ordering ensures deliveries at expiry are accepted."""
import heapq
import itertools

class EventQueue:
    def __init__(self):
        self._heap = []
        self._sequence = itertools.count()

    def push(self, time, kind, identifier):
        priority = {"at_restaurant": 0, "pickup": 1, "delivery": 2, "arrival": 3,
                    "ready": 4, "traffic_change": 4, "rider_offline": 4,
                    "rider_online": 4, "deadline": 4, "expiry": 5, "cutoff": 6}[kind]
        heapq.heappush(self._heap, (time, priority, next(self._sequence), kind, identifier))

    def __bool__(self):
        return bool(self._heap)

    def pop(self):
        time, _, _, kind, identifier = heapq.heappop(self._heap)
        return time, kind, identifier

    def peek_time(self):
        return self._heap[0][0]
