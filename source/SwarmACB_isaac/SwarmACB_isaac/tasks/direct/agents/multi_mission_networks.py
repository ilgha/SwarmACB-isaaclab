"""Mission-independent skills and mission-specific OC controllers.

The actor's legacy module names are retained so exported mission actors can be
played by the OC2 viewers. Binding shares parameters, not recurrent state.
"""

from __future__ import annotations

import copy

import torch
from torch import nn

from .learned_option_critic_networks import LearnedOptionActor
from .network_config import PAPER_PARITY_VERSION


LIBRARY_MODULES = (
    "attention_encoder", "attention_head", "option_sensor_encoder", "action_heads",
)
LIBRARY_NAMES = (*LIBRARY_MODULES, "log_std")
RECURRENT_LIBRARY_MODULES = (
    "manager_encoder", "manager_lstm", *LIBRARY_MODULES,
    "option_lstm", "option_output_encoder",
)
META_LIBRARY_MODULES = (
    "mask_encoder", "mask_lstm", *LIBRARY_MODULES,
    "option_lstm", "option_output_encoder",
)
OBSERVATION_CONTRACT = {
    "paper_parity_version": PAPER_PARITY_VERSION,
    "channels": 24,
    "order": "8_proximity,8_light,3_ground,ztilde,4_rab",
    "preprocessing": "environment_full_policy_observations_v1",
    "mission_conditioned": False,
    "action_transform": "clip_minus3_3_divide3",
}


def make_actor(cfg, *, private_manager=False, fixed_option_steps=0):
    return LearnedOptionActor(
        obs_dim=24, act_dim=2, num_options=cfg.num_options,
        hidden=cfg.hidden_dim, num_layers=cfg.num_layers,
        memory_size=cfg.memory_size, option_hidden=cfg.option_hidden_dim,
        option_num_layers=cfg.option_num_layers,
        option_memory_size=cfg.option_memory_size,
        initial_termination_probability=cfg.initial_termination_probability,
        initial_log_std=cfg.initial_log_std,
        reactive_intra_options=cfg.reactive_intra_options, linear_intra_options=False,
        private_manager=private_manager, fixed_option_steps=fixed_option_steps,
        separate_selector=False, epsilon_greedy_selector=not cfg.ppo_selector, squash_actions=False,
        option_selector_temperature=cfg.option_selector_temperature,
    )


def is_library_key(key, names=LIBRARY_NAMES):
    return key.split(".", 1)[0] in names


class SharedOptionLibrary(nn.Module):
    """All parameters on the sensor-to-wheel path, including recurrent masks."""

    def __init__(self, actor: LearnedOptionActor):
        super().__init__()
        if actor.linear_intra_options:
            raise ValueError("OC3 supports full OC2 or OC2-mini, not nano")
        self.architecture = "reactive" if actor.reactive_intra_options else "recurrent"
        modules = LIBRARY_MODULES if actor.reactive_intra_options else RECURRENT_LIBRARY_MODULES
        if actor.private_manager:
            self.architecture = "recurrent_private_manager"
            modules = META_LIBRARY_MODULES
        self.library_names = (*modules, "log_std")
        for name in modules:
            setattr(self, name, copy.deepcopy(getattr(actor, name)))
        self.log_std = nn.Parameter(actor.log_std.detach().clone())

    def bind(self, actor: LearnedOptionActor):
        expected = "reactive" if actor.reactive_intra_options else "recurrent"
        if actor.private_manager:
            expected = "recurrent_private_manager"
        if expected != self.architecture:
            raise ValueError("Library and actor architectures differ")
        for name in self.library_names:
            setattr(actor, name, getattr(self, name))

    def freeze(self):
        self.requires_grad_(False)
        return self

    def gradient_payload(self):
        return {
            name: None if parameter.grad is None else parameter.grad.detach().cpu().clone()
            for name, parameter in self.named_parameters()
        }


class MissionOptionController:
    """Partition an existing OC2 actor without changing its forward pass."""

    def __init__(self, actor, library):
        self.actor = actor
        self.library = library
        library.bind(actor)

    def private_parameters(self):
        return [p for name, p in self.actor.named_parameters()
                if not is_library_key(name, self.library.library_names)]

    def private_state_dict(self):
        return {k: v for k, v in self.actor.state_dict().items()
                if not is_library_key(k, self.library.library_names)}

    def load_private_state_dict(self, state):
        expected = self.private_state_dict()
        if set(state) != set(expected):
            raise ValueError("Mission-controller checkpoint keys do not match")
        merged = self.actor.state_dict()
        merged.update(state)
        self.actor.load_state_dict(merged, strict=True)


def average_gradients(library, payloads):
    """Equal mission weights, including zero contribution for unused skills."""
    if not payloads:
        raise ValueError("At least one mission gradient is required")
    names = set(dict(library.named_parameters()))
    if any(set(payload) != names for payload in payloads):
        raise ValueError("Shared gradient keys do not match the library")
    for name, parameter in library.named_parameters():
        gradients = [payload[name] for payload in payloads if payload[name] is not None]
        if not gradients:
            parameter.grad = None
            continue
        if any(g.shape != parameter.shape or not torch.isfinite(g).all() for g in gradients):
            raise FloatingPointError(f"Invalid shared gradient for {name}")
        parameter.grad = sum(g.to(parameter.device) for g in gradients) / len(payloads)


def gradient_alignment(payloads):
    """Cosines of shared task gradients, without concatenating large tensors."""
    result = {}
    for i, first in enumerate(payloads):
        first_sq = sum(float(g.double().square().sum()) for g in first.values() if g is not None)
        result[f"norm/{i}"] = first_sq ** 0.5
        for j in range(i):
            second = payloads[j]
            second_sq = sum(float(g.double().square().sum()) for g in second.values() if g is not None)
            dot = sum(float(g.double().mul(second[k].double()).sum())
                      for k, g in first.items() if g is not None and second[k] is not None)
            # A zero vector has no direction; do not log it as aligned/conflicting.
            if first_sq > 0 and second_sq > 0:
                result[f"cosine/{j}/{i}"] = max(-1.0, min(1.0, dot / (first_sq * second_sq) ** 0.5))
    return result
