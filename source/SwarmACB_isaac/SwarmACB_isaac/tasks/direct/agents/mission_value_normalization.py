"""Per-mission PopArt with raw-unit values at every public network interface."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class PopArtLinear(nn.Module):
    """Train a normalized linear head, but return its unnormalized prediction."""

    def __init__(self, linear):
        super().__init__()
        if not isinstance(linear, nn.Linear) or linear.out_features != 1 or linear.bias is None:
            raise ValueError("PopArt requires a scalar affine value head")
        # Retain the Parameter objects already held by the critic optimizer.
        self.weight = linear.weight
        self.bias = linear.bias
        self.register_buffer("popart_mean", self.weight.new_zeros(()))
        self.register_buffer("popart_scale", self.weight.new_ones(()))

    def forward(self, inputs):
        return F.linear(inputs, self.weight, self.bias) * self.popart_scale + self.popart_mean

    @torch.no_grad()
    def rescale(self, mean, scale, optimizer):
        ratio = self.popart_scale / scale
        self.weight.mul_(ratio)
        self.bias.mul_(self.popart_scale).add_(self.popart_mean - mean).div_(scale)
        # The normalized residual, and hence the head gradient, changes by ratio.
        for parameter in (self.weight, self.bias):
            state = optimizer.state.get(parameter, {})
            for key in ("exp_avg",):
                if key in state:
                    state[key].mul_(ratio)
            for key in ("exp_avg_sq", "max_exp_avg_sq"):
                if key in state:
                    state[key].mul_(ratio.square())
        self.popart_mean.fill_(mean)
        self.popart_scale.fill_(scale)


class MissionValueNormalizer:
    """One return distribution for ALL comparable value heads in a mission."""

    def __init__(self, trainer, beta=0.01, min_scale=1.0):
        if not math.isfinite(beta) or not 0 < beta <= 1:
            raise ValueError("popart_beta must be in (0, 1]")
        if not math.isfinite(min_scale) or min_scale <= 0:
            raise ValueError("popart_min_scale must be positive")
        self.beta, self.min_scale = float(beta), float(min_scale)
        self.mean, self.variance, self.scale, self.updates = 0.0, 1.0, 1.0, 0
        self.heads = []
        for index, head in enumerate(trainer.actor.option_value_heads):
            wrapped = PopArtLinear(head)
            trainer.actor.option_value_heads[index] = wrapped
            self.heads.append((wrapped, trainer.actor_optimizer))
        for name in ("team_critic", "action_critic", "option_critic"):
            critic = getattr(trainer, name)
            critic.value_head = PopArtLinear(critic.value_head)
            self.heads.append((critic.value_head, trainer.critic_optimizer))

    def normalize(self, value):
        return (value - self.mean) / self.scale

    @torch.no_grad()
    def update(self, targets):
        values = targets.detach().double()
        if not values.numel() or not torch.isfinite(values).all():
            raise FloatingPointError("PopArt needs nonempty finite rollout returns")
        variance, mean = torch.var_mean(values, unbiased=False)
        mean, variance = float(mean), float(variance)
        rate = self.beta if self.updates else 1.0
        delta = mean - self.mean
        new_mean = self.mean + rate * delta
        new_variance = ((1 - rate) * self.variance + rate * variance
                        + rate * (1 - rate) * delta * delta)
        scale = max(self.min_scale, math.sqrt(max(0.0, new_variance)))
        if not all(math.isfinite(x) for x in (new_mean, new_variance, scale)):
            raise FloatingPointError("Non-finite PopArt statistics")
        for head, optimizer in self.heads:
            head.rescale(new_mean, scale, optimizer)
        self.mean, self.variance, self.scale = new_mean, new_variance, scale
        self.updates += 1

    def state_dict(self):
        return {name: getattr(self, name) for name in
                ("beta", "min_scale", "mean", "variance", "scale", "updates")}

    def load_state_dict(self, state):
        if set(state) != set(self.state_dict()):
            raise ValueError("Invalid PopArt checkpoint statistics")
        if state["beta"] != self.beta or state["min_scale"] != self.min_scale:
            raise ValueError("PopArt configuration differs from the checkpoint")
        if (not all(math.isfinite(float(v)) for v in state.values())
                or state["variance"] < 0 or state["scale"] <= 0 or state["updates"] < 0):
            raise ValueError("Invalid PopArt checkpoint statistics")
        for name, value in state.items():
            setattr(self, name, value)
        # The head state_dicts must already have been restored. Never rescale twice.
        for head, _ in self.heads:
            if not (math.isclose(float(head.popart_mean), self.mean, rel_tol=1e-6, abs_tol=1e-5)
                    and math.isclose(float(head.popart_scale), self.scale, rel_tol=1e-6)):
                raise ValueError("PopArt heads and mission statistics disagree")


def raw_value_state_dict(state):
    """Fold PopArt into affine heads for unchanged OC2 playback loaders."""
    result = {key: value.detach().clone() for key, value in state.items()}
    for key in list(result):
        if not key.endswith("popart_mean"):
            continue
        prefix = key[:-len("popart_mean")]
        mean = result.pop(key)
        scale = result.pop(prefix + "popart_scale")
        result[prefix + "weight"].mul_(scale)
        result[prefix + "bias"].mul_(scale).add_(mean)
    return result
