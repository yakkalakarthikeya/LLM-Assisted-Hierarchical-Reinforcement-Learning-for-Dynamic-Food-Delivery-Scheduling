from food_delivery_rl.config import Config

def small_config():
    cfg = Config()
    cfg.simulation.network = "grid"
    cfg.simulation.orders = 8
    cfg.simulation.riders = 3
    cfg.simulation.restaurants = 2
    cfg.simulation.arrival_horizon = 12
    cfg.simulation.deadline_min = 30
    cfg.simulation.deadline_max = 45
    cfg.ppo.hidden = 16
    cfg.ppo.epochs = 1
    cfg.ppo.rollout = 4
    cfg.ppo.minibatch = 4
    return cfg
