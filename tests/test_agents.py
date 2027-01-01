import unittest
import torch
from food_delivery_rl.agents.masking import masked_categorical
from food_delivery_rl.agents.policy import DispatchPolicy
from food_delivery_rl.agents.ppo import PPOTrainer, Transition, advantages
from food_delivery_rl.simulator.environment import DeliveryEnvironment
from food_delivery_rl.scheduling.state import StateBuilder
from tests.helpers import small_config

class AgentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)

    def test_mask(self):
        dist = masked_categorical(torch.tensor([[100., 0.]]), torch.tensor([[False, True]]))
        self.assertEqual(dist.sample().item(), 1)
        self.assertRaises(ValueError, masked_categorical, torch.zeros(1, 2), torch.zeros(1, 2, dtype=torch.bool))

    def test_feature_ablations_keep_masks(self):
        import numpy as np
        from food_delivery_rl.scheduling.state import ORDER_NAMES, GLOBAL_NAMES
        env = DeliveryEnvironment(small_config(), 12)
        full = StateBuilder().build(env)
        numeric = StateBuilder(include_context=False).build(env)
        scarce = StateBuilder(include_scarcity=False).build(env)
        np.testing.assert_array_equal(full.mask, numeric.mask)
        np.testing.assert_array_equal(full.mask, scarce.mask)
        self.assertTrue(np.all(numeric.order_features[:, ORDER_NAMES.index("delay_risk"):] == 0))
        self.assertTrue(np.all(scarce.order_features[:, ORDER_NAMES.index("conflict")] == 0))
        self.assertEqual(scarce.global_features[GLOBAL_NAMES.index("busy_fraction")], 0)

    def test_policy_and_update(self):
        for kind in ("hierarchical", "single"):
            with self.subTest(kind=kind):
                cfg = small_config()
                env = DeliveryEnvironment(cfg, 9)
                policy = DispatchPolicy(16, kind)
                transitions = []
                for _ in range(4):
                    if env.done:
                        env.reset(10)
                    obs = StateBuilder().build(env)
                    decision = policy.act(obs)
                    self.assertTrue(obs.mask[decision.order_index, decision.rider_index])
                    reward = env.assign(obs.orders[decision.order_index].id, obs.riders[decision.rider_index].id)
                    transitions.append(Transition(decision, reward, env.done))
                logp, _, _ = policy.evaluate_batch([t.decision for t in transitions])
                self.assertTrue(torch.allclose(logp.detach(), torch.tensor([t.decision.log_prob for t in transitions]), atol=1e-5))
                before = [p.detach().clone() for p in policy.parameters()]
                PPOTrainer(policy, cfg.ppo, 5).update(transitions)
                self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, policy.parameters())))

    def test_gae_terminal(self):
        class D:
            value = 2
        adv, returns = advantages([Transition(D(), 3, True)], 100, .99, .95)
        self.assertAlmostEqual(adv[0], 1)
        self.assertAlmostEqual(returns[0], 3)
