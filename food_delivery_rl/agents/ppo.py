"""On-policy clipped PPO with joint log probabilities and generalized advantage estimation."""
from dataclasses import dataclass
import numpy as np
import torch

@dataclass
class Transition:
    decision: object
    reward: float
    done: bool

def advantages(transitions, bootstrap, gamma, lam):
    adv = np.zeros(len(transitions), dtype=np.float32)
    carry = 0.0
    next_value = bootstrap
    for i in range(len(transitions)-1, -1, -1):
        t = transitions[i]
        alive = 1.0 - float(t.done)
        delta = t.reward + gamma * next_value * alive - t.decision.value
        carry = delta + gamma * lam * alive * carry
        adv[i] = carry
        next_value = t.decision.value
    returns = adv + np.array([t.decision.value for t in transitions], dtype=np.float32)
    return adv, returns

class PPOTrainer:
    def __init__(self, policy, config, seed):
        self.policy, self.config = policy, config
        self.optimizer = torch.optim.Adam(policy.parameters(), lr=config.learning_rate)
        self.rng = np.random.default_rng(seed)

    def update(self, transitions, bootstrap=0.0):
        c = self.config
        adv, returns = advantages(transitions, bootstrap, c.gamma, c.gae_lambda)
        if len(adv) > 1:
            adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        tensor = self.policy.tensor
        a, target = tensor(adv), tensor(returns)
        old = tensor([t.decision.log_prob for t in transitions])
        stats = []
        for _ in range(c.epochs):
            for idx in np.array_split(self.rng.permutation(len(transitions)),
                                      max(1, int(np.ceil(len(transitions)/c.minibatch)))):
                ids = tensor(idx, torch.long)
                decisions = [transitions[int(i)].decision for i in idx]
                logp, entropy, values = self.policy.evaluate_batch(decisions)
                ratio = (logp - old[ids]).exp()
                clipped = ratio.clamp(1-c.clip, 1+c.clip)
                actor = -torch.minimum(ratio*a[ids], clipped*a[ids]).mean()
                value_loss = (values-target[ids]).square().mean()
                loss = actor + c.value_coef * value_loss - c.entropy * entropy.mean()
                self.optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), c.max_grad_norm)
                self.optimizer.step()
                stats.append([loss.item(), actor.item(), value_loss.item(), entropy.mean().item(),
                              ((ratio-1) - (logp-old[ids])).mean().item()])
        means = np.mean(stats, axis=0)
        return dict(zip(("loss", "actor_loss", "value_loss", "entropy", "approx_kl"), map(float, means)))
