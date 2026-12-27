"""Deterministic departure-time traffic forecast shared by planning and execution."""
def traffic_factor(config, time):
    if config.traffic_start <= time < config.traffic_end:
        return config.traffic * config.traffic_peak
    return config.traffic

def travel_minutes(distance, time, config):
    return distance / config.speed * traffic_factor(config, time)
