"""Reconstruct visual snapshots from real simulator decisions and routes."""
from ..simulator.models import Rider

def snapshot(env, time):
    visible = [o for o in env.orders if o.arrival <= time]
    decisions = [d for d in env.decisions if d["time"] <= time]
    trips = {d["order"]: d["route"] for d in decisions}
    statuses = {}
    for o in visible:
        if o.completed_at is not None and o.completed_at <= time:
            status = "completed"
        elif o.picked_at is not None and o.picked_at <= time:
            status = "picked_up"
        elif o.assigned_at is not None and o.assigned_at <= time:
            status = "reserved" if time < trips[o.id].departure else "assigned"
        elif o.unserved_at is not None and o.unserved_at <= time:
            status = "unserved"
        else:
            status = "pending"
        statuses[o.id] = status
    positions = {}
    for rider in env.riders:
        pos = env.initial_locations[rider.id]
        state = "available"
        for decision in decisions:
            if decision["rider"] != rider.id or decision["route"].departure > time:
                continue
            route = decision["route"]
            if time >= route.finish:
                pos, state = route.customer, "available"
            else:
                proxy = Rider(rider.id, route.origin, route=route)
                pos = proxy.position(time)
                state = ("to_pickup" if time < route.pickup_arrival else
                         "waiting_pickup" if time < route.pickup else "delivering")
        window = env.outage_windows.get(rider.id)
        if state == "available" and window and window[0] <= time < window[1]:
            state = "offline"
        positions[rider.id] = (pos, state)
    return visible, statuses, positions, decisions
