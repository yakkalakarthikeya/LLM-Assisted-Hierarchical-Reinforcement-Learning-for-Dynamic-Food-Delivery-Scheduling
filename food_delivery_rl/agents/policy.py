"""Two sequential actors with a shared critic, or one joint-pair actor."""
from dataclasses import dataclass
import numpy as np
import torch
from torch import nn
from .networks import SetActor, SetValue
from .masking import masked_categorical
from ..scheduling.state import ORDER_INPUT, RIDER_INPUT

@dataclass
class Decision:
    order_index: int
    rider_index: int
    log_prob: float
    value: float
    observation: object
    rider_input: np.ndarray | None = None
    rider_mask: np.ndarray | None = None

class DispatchPolicy(nn.Module):
    def __init__(self, hidden=64, kind="hierarchical"):
        super().__init__()
        if kind not in ("hierarchical", "single"):
            raise ValueError("Policy kind must be hierarchical or single")
        self.kind = kind
        self.hidden = hidden
        if kind == "hierarchical":
            self.order_actor = SetActor(ORDER_INPUT, hidden)
            self.rider_actor = SetActor(RIDER_INPUT, hidden)
            self.critic = SetValue(ORDER_INPUT, hidden)
        else:
            self.pair_actor = SetActor(RIDER_INPUT, hidden)
            self.critic = SetValue(RIDER_INPUT, hidden)

    @property
    def device(self):
        return next(self.parameters()).device

    def tensor(self, data, dtype=torch.float32):
        return torch.as_tensor(data, dtype=dtype, device=self.device)

    def critic_input(self, obs):
        if self.kind == "hierarchical":
            return obs.order_input(), obs.order_mask
        return obs.pair_input(), obs.mask.reshape(-1)

    @torch.no_grad()
    def value(self, obs):
        x, mask = self.critic_input(obs)
        return float(self.critic(self.tensor(x)[None], self.tensor(mask, torch.bool)[None]).item())

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        x, mask = self.critic_input(obs)
        x, mask = self.tensor(x)[None], self.tensor(mask, torch.bool)[None]
        value = float(self.critic(x, mask).item())
        def choose(dist):
            return dist.logits.argmax(dim=-1) if deterministic else dist.sample()
        if self.kind == "single":
            dist = masked_categorical(self.pair_actor(x, mask), mask)
            action = choose(dist)
            i, j = divmod(int(action.item()), len(obs.riders))
            return Decision(i, j, float(dist.log_prob(action).item()), value, obs)
        od = masked_categorical(self.order_actor(x, mask), mask)
        a = choose(od)
        i = int(a.item())
        rx, rm = obs.rider_input(i), obs.mask[i].copy()
        rt, mt = self.tensor(rx)[None], self.tensor(rm, torch.bool)[None]
        rd = masked_categorical(self.rider_actor(rt, mt), mt)
        b = choose(rd)
        return Decision(i, int(b.item()), float((od.log_prob(a) + rd.log_prob(b)).item()),
                        value, obs, rx, rm)

    @torch.no_grad()
    def probabilities(self, obs, order_index):
        """Actual masked policy probabilities for inspection, conditional on the selected order."""
        x, mask = self.critic_input(obs)
        x, mask = self.tensor(x)[None], self.tensor(mask, torch.bool)[None]
        if self.kind == "single":
            p = masked_categorical(self.pair_actor(x, mask), mask).probs[0]
            pairs = p.reshape(len(obs.orders), len(obs.riders)).cpu().numpy()
            order = pairs.sum(axis=1)
            rider = pairs[order_index] / max(float(order[order_index]), 1e-12)
            return order, rider
        order = masked_categorical(self.order_actor(x, mask), mask).probs[0]
        rx = self.tensor(obs.rider_input(order_index))[None]
        rm = self.tensor(obs.mask[order_index], torch.bool)[None]
        rider = masked_categorical(self.rider_actor(rx, rm), rm).probs[0]
        return order.cpu().numpy(), rider.cpu().numpy()

    def evaluate_batch(self, decisions):
        def pad(arrays, masks):
            size = max(len(x) for x in arrays)
            data = np.zeros((len(arrays), size, arrays[0].shape[-1]), dtype=np.float32)
            valid = np.zeros((len(arrays), size), dtype=bool)
            for i, (x, m) in enumerate(zip(arrays, masks)):
                data[i, :len(x)] = x
                valid[i, :len(m)] = m
            return self.tensor(data), self.tensor(valid, torch.bool)
        xs, masks = zip(*(self.critic_input(d.observation) for d in decisions))
        x, mask = pad(xs, masks)
        values = self.critic(x, mask)
        if self.kind == "single":
            actions = self.tensor([d.order_index * len(d.observation.riders) + d.rider_index for d in decisions], torch.long)
            dist = masked_categorical(self.pair_actor(x, mask), mask)
            return dist.log_prob(actions), dist.entropy(), values
        actions = self.tensor([d.order_index for d in decisions], torch.long)
        od = masked_categorical(self.order_actor(x, mask), mask)
        rx, rm = pad([d.rider_input for d in decisions], [d.rider_mask for d in decisions])
        rd = masked_categorical(self.rider_actor(rx, rm), rm)
        riders = self.tensor([d.rider_index for d in decisions], torch.long)
        return od.log_prob(actions) + rd.log_prob(riders), od.entropy() + rd.entropy(), values
