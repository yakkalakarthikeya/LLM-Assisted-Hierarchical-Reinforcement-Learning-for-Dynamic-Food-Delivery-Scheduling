"""Masked categorical distributions, with explicit empty-mask checks."""
import torch
from torch.distributions import Categorical

def masked_categorical(logits, mask):
    mask = mask.bool()
    if not bool(mask.any(dim=-1).all()):
        raise ValueError("Every action set must contain at least one feasible action")
    return Categorical(logits=logits.masked_fill(~mask, -1e9))
