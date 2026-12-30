# Copyright (c) 2025 SwarmACB Project
# SPDX-License-Identifier: BSD-3-Clause

"""Dependency-free network configuration shared by training and audits."""

from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
import subprocess
from typing import Any, Mapping


PAPER_PARITY_VERSION = 6


def validate_episode_clock(steps: int, period: int, deadline_mode: str) -> None:
    if deadline_mode not in ("interrupted", "terminal"):
        raise ValueError("deadline_mode must be interrupted or terminal")
    if type(period) is not int or period <= 0 or steps <= 0 or steps % period:
        raise ValueError("Episode length must be divisible by a positive integer decision period")


@lru_cache(maxsize=1)
def source_revision() -> str | None:
    if os.environ.get("SWARM_REVISION"):
        return os.environ["SWARM_REVISION"]
    try:
        return subprocess.check_output(
            ["git", "-C", str(Path(__file__).parent), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def training_protocol(env, cfg) -> dict:
    """Keep resume and evaluation tied to the task and clock actually used."""
    spec = getattr(env, "spec", None)
    return {
        "task": getattr(spec, "id", None),
        "revision": source_revision(),
        "episode_length_s": getattr(env.unwrapped.cfg, "episode_length_s", None),
        "deadline_mode": getattr(env.unwrapped.cfg, "deadline_mode", "interrupted"),
        "decision_period": cfg.decision_period,
        "total_timesteps": cfg.total_timesteps,
        "critic_profile": getattr(cfg, "critic_profile", None),
    }


def check_resume_protocol(checkpoint, env, cfg) -> None:
    expected = training_protocol(env, cfg)
    actual = checkpoint.get("protocol", {})
    # Extending the training budget is allowed, but don't change the experiment.
    for key in ("task", "episode_length_s", "deadline_mode", "decision_period", "critic_profile"):
        if actual.get(key) != expected[key]:
            raise ValueError(f"Checkpoint {key} mismatch: {actual.get(key)!r} vs {expected[key]!r}")


def apply_network_settings(
    cfg: Any,
    network: Mapping[str, Any],
    critic: Mapping[str, Any],
    variant: str,
    block: Mapping[str, Any],
) -> Any:
    """Apply ML-Agents network settings to actor and centralized critic.

    Unity constructs both networks from the same ``NetworkSettings`` object.
    ``critic_settings`` is an Isaac-only escape hatch; omitted fields must
    therefore inherit the corresponding actor setting.
    """
    cfg.hidden_dim = network.get("hidden_units", cfg.hidden_dim)
    cfg.num_layers = network.get("num_layers", cfg.num_layers)
    cfg.critic_hidden_dim = critic.get("hidden_units", cfg.hidden_dim)
    cfg.critic_num_layers = critic.get("num_layers", cfg.num_layers)
    cfg.critic_num_heads = critic.get("num_heads", cfg.critic_num_heads)

    if hasattr(cfg, "num_options"):
        cfg.num_options = network.get(
            "num_options",
            block.get("num_options", cfg.num_options),
        )
    if hasattr(cfg, "option_hidden_dim"):
        cfg.option_hidden_dim = network.get(
            "option_hidden_units",
            cfg.option_hidden_dim,
        )
        cfg.option_num_layers = network.get(
            "option_num_layers",
            cfg.option_num_layers,
        )
    if hasattr(cfg, "reactive_intra_options"):
        reactive = network.get("reactive_intra_options", cfg.reactive_intra_options)
        if not isinstance(reactive, bool):
            raise ValueError("reactive_intra_options must be a YAML boolean")
        cfg.reactive_intra_options = reactive
    if hasattr(cfg, "linear_intra_options"):
        linear = network.get("linear_intra_options", cfg.linear_intra_options)
        if not isinstance(linear, bool):
            raise ValueError("linear_intra_options must be a YAML boolean")
        if linear and not cfg.reactive_intra_options:
            raise ValueError("linear_intra_options requires reactive_intra_options")
        cfg.linear_intra_options = linear

    memory = network.get("memory", {})
    cfg.recurrent = bool(memory) or variant == "cyclamen"
    if cfg.recurrent:
        cfg.memory_size = memory.get("memory_size", cfg.memory_size)
        cfg.sequence_length = memory.get("sequence_length", cfg.sequence_length)
        if hasattr(cfg, "option_memory_size"):
            cfg.option_memory_size = memory.get(
                "option_memory_size",
                cfg.option_memory_size,
            )

    return cfg
