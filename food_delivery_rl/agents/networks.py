"""Permutation-equivariant candidate scoring and permutation-invariant value estimation."""
import torch
from torch import nn

def pooled(encoded, mask):
    weights = mask.unsqueeze(-1)
    mean = (encoded * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1)
    maximum = encoded.masked_fill(~weights, -1e9).amax(dim=1)
    return torch.cat((mean, maximum), dim=-1)

class Encoder(nn.Module):
    def __init__(self, inputs, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(inputs, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh())

    def forward(self, x):
        return self.net(x)

class SetActor(nn.Module):
    def __init__(self, inputs, hidden):
        super().__init__()
        self.encoder = Encoder(inputs, hidden)
        self.score = nn.Sequential(nn.Linear(hidden * 3, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, x, mask):
        encoded = self.encoder(x)
        context = pooled(encoded, mask).unsqueeze(1).expand(-1, x.size(1), -1)
        return self.score(torch.cat((encoded, context), dim=-1)).squeeze(-1)

class SetValue(nn.Module):
    def __init__(self, inputs, hidden):
        super().__init__()
        self.encoder = Encoder(inputs, hidden)
        self.value = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def forward(self, x, mask):
        return self.value(pooled(self.encoder(x), mask)).squeeze(-1)
