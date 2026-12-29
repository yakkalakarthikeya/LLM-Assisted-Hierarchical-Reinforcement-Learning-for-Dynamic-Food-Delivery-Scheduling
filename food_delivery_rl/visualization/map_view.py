"""Map geometry and route serialization using the cached OSM road geometry."""
from functools import lru_cache

from .replay import snapshot

@lru_cache(maxsize=4)
def road_geometry(router):
    return [[round(a[0], 6), round(a[1], 6), round(b[0], 6), round(b[1], 6), int(major)]
            for a, b, major in router.display_roads()]

@lru_cache(maxsize=4)
def road_labels(router):
    return router.road_labels()

def route_data(route):
    def path_data(path):
        return dict(points=path.points, lengths=path.segment_km) if path else None
    return dict(origin=route.origin, restaurant=route.restaurant, customer=route.customer,
                departure=route.departure, pickup_arrival=route.pickup_arrival,
                pickup=route.pickup, finish=route.finish,
                approach=path_data(route.approach_path), delivery=path_data(route.delivery_path))

def reported_urgent(order):
    if order.context and order.context.source != "neutral":
        return order.context.contextual_urgency >= .7
    return any("urgent" in message.lower() or "earlier delays" in message.lower()
               for message in order.messages)

def map_payload(env, time, selected=None, playing=False, rate=1):
    visible, statuses, positions, decisions = snapshot(env, time)
    active = {}
    selected_route = None
    selected_rider = None
    for d in decisions:
        if d["finish"] > time:
            active[d["rider"]] = route_data(d["route"])
        if d["order"] == selected:
            selected_route = route_data(d["route"])
            selected_rider = d["rider"]
    selected_restaurant = next((o.restaurant.id for o in visible if o.id == selected), None)
    restaurants = [dict(id=r.id, point=r.location,
                        delayed=any(o.restaurant.id == r.id and o.ready_at > o.arrival + env.config.simulation.prep_max
                                    for o in visible)) for r in env.restaurants]
    orders = [dict(id=o.id, point=o.customer, restaurant=o.restaurant.id, status=statuses[o.id],
                   urgent=reported_urgent(o)) for o in visible]
    riders = [dict(id=k, point=p, state=s, route=active.get(k)) for k, (p,s) in positions.items()]
    return dict(bounds=env.router.bounds, roads=road_geometry(env.router), labels=road_labels(env.router), restaurants=restaurants,
                orders=orders, riders=riders, selected=selected, selected_route=selected_route,
                selected_rider=selected_rider, selected_restaurant=selected_restaurant,
                time=time, next_time=max(time, env.now), playing=playing, rate=rate)
