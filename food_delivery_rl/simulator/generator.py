"""Seeded scenario generation with text signals independent of numeric deadlines."""
import numpy as np
from .models import Restaurant, Order, Rider

def generate(config, seed, router=None):
    rng = np.random.default_rng(seed)
    s = config
    if router is None:
        from .spatial import GridRouter
        router = GridRouter(s.city_size)
    locations = router.sample(rng, s.restaurants + s.riders - s.rider_shortage)
    restaurants = [Restaurant(f"R{i+1}", locations[i]) for i in range(s.restaurants)]
    riders = [Rider(f"V{i+1}", locations[s.restaurants+i]) for i in range(s.riders - s.rider_shortage)]
    if s.batch_arrival:
        times = np.zeros(s.orders)
    elif s.scenario == "unseen":
        # A burst mixed with uniform arrivals tests a shifted arrival distribution.
        times = np.where(rng.random(s.orders) < 0.65,
                         rng.normal(s.arrival_horizon * 0.55, s.arrival_horizon * 0.08, s.orders),
                         rng.uniform(0, s.arrival_horizon, s.orders))
        times = np.sort(np.clip(times, 0, s.arrival_horizon))
    else:
        times = np.sort(rng.uniform(0, s.arrival_horizon, s.orders))
    orders = []
    for i, arrival in enumerate(times):
        restaurant = restaurants[int(rng.integers(len(restaurants)))]
        customer = router.sample(rng, 1)[0]
        prep = float(rng.uniform(s.prep_min, s.prep_max) + s.prep_delay)
        deadline = float(arrival + rng.uniform(s.deadline_min, s.deadline_max))
        messages = []
        priority = int(rng.random() < s.urgency_probability)
        # Text is an imperfect signal of the latent customer delay sensitivity.
        if rng.random() < (0.85 if priority else 0.08):
            messages.append("Customer reports two earlier delays and urgently needs this order.")
        if s.prep_delay > 0:
            messages.append("Restaurant kitchen is overloaded and preparation may take additional time.")
        if s.traffic_peak > 1.8 and rng.random() < 0.65:
            messages.append("Operations reports congestion near the pickup area and possible rider delays.")
        if s.rider_shortage and rng.random() < 0.35:
            messages.append("Operations reports a staffing disruption affecting dispatch.")
        if not messages:
            messages.append("Restaurant confirms the order is being prepared as usual.")
        orders.append(Order(f"O{i+1:04}", restaurant, f"C{i+1:04}", customer,
                            float(arrival), deadline, prep, tuple(messages), priority=priority))
    return restaurants, riders, orders
