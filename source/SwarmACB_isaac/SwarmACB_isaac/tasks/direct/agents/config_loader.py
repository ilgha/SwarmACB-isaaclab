# Copyright (c) 2025 SwarmACB Project
# SPDX-License-Identifier: BSD-3-Clause

"""YAML configuration loader for SwarmACB training configs.

Usage
-----
    from SwarmACB_isaac.tasks.direct.agents.config_loader import load_config

    run_name, variant, cfg, env_overrides = load_config("configs/DirGate_cyclamen.yaml")
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from .poca_trainer import POCAConfig
from .option_critic_trainer import FixedOptionCriticConfig
from .learned_option_critic_trainer import LearnedOptionCriticConfig
from .network_config import apply_network_settings


# ──────────────────────────────────────────────────────────────────────
#  Public API
# ──────────────────────────────────────────────────────────────────────

def load_config(path: str | Path) -> tuple[str, str, Any, dict[str, Any]]:
    """Load an ML-Agents-style YAML and return everything the trainer needs.

    Returns
    -------
    run_name : str
        The behaviour key (e.g. ``"DirGate_dandelion"``).
    variant : str
        CASA variant extracted from the config.
    cfg : POCAConfig | FixedOptionCriticConfig | LearnedOptionCriticConfig
        Fully populated trainer config.
    env_overrides : dict
        Keys that should be applied to the env cfg.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with open(path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    behaviors = raw.get("behaviors", raw)
    if not behaviors:
        raise ValueError("Config must have a top-level 'behaviors' key.")

    # Take the first (and usually only) behaviour block
    run_name = next(iter(behaviors))
    block = behaviors[run_name]

    variant = block.get("variant", "dandelion")
    trainer_type = block.get("trainer_type", "poca").lower()
    hypers = block.get("hyperparameters", {})
    network = block.get("network_settings", {})
    critic = block.get("critic_settings", {})
    reward = block.get("reward_signals", {})
    environment = block.get("environment", {})
    task_id = block.get("task", environment.get("task", None))

    # Build the selected trainer config.
    if trainer_type in (
        "learned_option_critic",
        "option_critic_2",
        "learned_oc",
        "oc2",
    ):
        cfg = LearnedOptionCriticConfig()
        cfg.trainer_type = "learned_option_critic"
    elif trainer_type in ("option_critic", "fixed_option_critic", "fixed_oc", "oc"):
        cfg = FixedOptionCriticConfig()
        cfg.trainer_type = "option_critic"
    elif trainer_type == "poca":
        cfg = POCAConfig()
        cfg.trainer_type = "poca"
    else:
        raise ValueError(f"Unsupported trainer_type: {trainer_type}")

    # Hyperparameters
    cfg.mini_batch_size = hypers.get("batch_size", cfg.mini_batch_size)
    cfg.lr = hypers.get("learning_rate", cfg.lr)
    cfg.beta = hypers.get("beta", cfg.beta)
    cfg.clip_eps = hypers.get("epsilon", cfg.clip_eps)
    cfg.lam = hypers.get("lambd", cfg.lam)
    cfg.num_epochs = hypers.get("num_epoch", cfg.num_epochs)
    option_critic_hyperparameters = {
        "termination_penalty": "termination_penalty",
        "termination_coef": "termination_coef",
        "termination_entropy_coef": "termination_entropy_coef",
        "value_coef": "value_coef",
        "option_value_coef": "option_value_coef",
        "baseline_coef": "baseline_coef",
        "intra_option_coef": "intra_option_coef",
        "selector_coef": "selector_coef",
        "local_option_value_coef": "local_option_value_coef",
        "option_entropy_coef": "option_entropy_coef",
        "option_balance_coef": "option_balance_coef",
        "option_balance_final_coef": "option_balance_final_coef",
        "action_baseline_coef": "action_baseline_coef",
        "option_baseline_coef": "option_baseline_coef",
        "attention_diversity_coef": "attention_diversity_coef",
        "attention_temporal_coef": "attention_temporal_coef",
        "initial_termination_probability": "initial_termination_probability",
        "termination_prior_probability": "termination_prior_probability",
        "termination_prior_coef": "termination_prior_coef",
        "termination_prior_final_coef": "termination_prior_final_coef",
        "initial_log_std": "initial_log_std",
        "min_log_std": "min_log_std",
        "max_log_std": "max_log_std",
        "max_grad_norm": "max_grad_norm",
        "actor_learning_rate": "actor_lr",
        "actor_max_grad_norm": "actor_max_grad_norm",
        "target_kl": "target_kl",
        "adaptive_actor_lr": "adaptive_actor_lr",
        "actor_lr_scale_min": "actor_lr_scale_min",
        "actor_lr_decay_factor": "actor_lr_decay_factor",
        "actor_lr_recovery_factor": "actor_lr_recovery_factor",
        "fused_optimizer": "fused_optimizer",
        "matmul_precision": "matmul_precision",
        "option_value_temperature": "option_selector_temperature",
        "option_selector_temperature": "option_selector_temperature",
        "option_epsilon_start": "option_epsilon_start",
        "option_epsilon_final": "option_epsilon_final",
        "option_epsilon_decay_fraction": "option_epsilon_decay_fraction",
    }
    for yaml_key, config_key in option_critic_hyperparameters.items():
        if hasattr(cfg, config_key):
            setattr(
                cfg,
                config_key,
                hypers.get(yaml_key, getattr(cfg, config_key)),
            )

    # Schedules: "linear" or "constant"  (default: constant)
    cfg.lr_schedule = hypers.get("learning_rate_schedule", "constant")
    cfg.eps_schedule = hypers.get("epsilon_schedule", "constant")
    cfg.beta_schedule = hypers.get("beta_schedule", "constant")
    if hasattr(cfg, "option_epsilon_schedule"):
        cfg.option_epsilon_schedule = hypers.get(
            "option_epsilon_schedule",
            cfg.option_epsilon_schedule,
        )

    # Unity passes one NetworkSettings object to actor and critic. Optional
    # critic_settings values override that shared architecture explicitly.
    apply_network_settings(cfg, network, critic, variant, block)
    if "profile" in critic:
        if cfg.trainer_type != "poca" or critic["profile"] not in ("unity", "paper"):
            raise ValueError("critic_settings.profile is only supported for POCA: unity or paper")
        cfg.critic_profile = critic["profile"]

    # Reward signals
    extrinsic = reward.get("extrinsic", {})
    cfg.gamma = extrinsic.get("gamma", cfg.gamma)
    cfg.reward_strength = extrinsic.get("strength", 1.0)

    # Training control
    cfg.total_timesteps = block.get("max_steps", cfg.total_timesteps)
    cfg.horizon = block.get("time_horizon", cfg.horizon)
    cfg.summary_freq = block.get("summary_freq", 120000)
    cfg.checkpoint_interval = block.get("checkpoint_interval", 120000)
    cfg.keep_checkpoints = block.get("keep_checkpoints", 5)

    # ML-Agents update-buffer threshold.
    cfg.buffer_size_hint = hypers.get("buffer_size", 0)

    # Environment
    cfg.decision_period = environment.get("decision_period", cfg.decision_period)

    # Logging / checkpoints named after the run
    cfg.log_dir = f"runs/{run_name}"
    cfg.checkpoint_dir = f"checkpoints/{run_name}"

    # ── Environment overrides ─────────────────────────────────────
    env_overrides: dict[str, Any] = {}
    if task_id is not None:
        env_overrides["task"] = task_id
    reserved_env_keys = {"task", "decision_period"}
    for key, value in environment.items():
        if key not in reserved_env_keys:
            env_overrides[key] = value

    return run_name, variant, cfg, env_overrides


# ──────────────────────────────────────────────────────────────────────
#  Pretty-print
# ──────────────────────────────────────────────────────────────────────

def print_config(run_name: str, variant: str, cfg: Any, env_ov: dict):
    """Print a human-readable summary matching ML-Agents console output."""
    trainer_type = getattr(cfg, "trainer_type", "poca")
    if trainer_type == "learned_option_critic":
        trainer_label = "Learned Option-Critic (Phase 2)"
    elif trainer_type == "option_critic":
        trainer_label = "Fixed Option-Critic (Phase 1)"
    else:
        trainer_label = "POCA"
    sep = "-" * 60
    print(f"\n{sep}")
    print(f"  SwarmACB Training Config")
    print(f"{sep}")
    print(f"  Run name        : {run_name}")
    print(f"  CASA variant    : {variant}")
    print(f"  Trainer         : {trainer_label}")
    print(f"{sep}")
    print(f"  Hyperparameters")
    print(f"    batch_size          : {cfg.mini_batch_size}")
    print(f"    learning_rate       : {cfg.lr}  (schedule: {cfg.lr_schedule})")
    print(f"    beta                : {cfg.beta}  (schedule: {cfg.beta_schedule})")
    print(f"    epsilon             : {cfg.clip_eps}  (schedule: {cfg.eps_schedule})")
    print(f"    lambd               : {cfg.lam}")
    print(f"    num_epoch           : {cfg.num_epochs}")
    print(f"    gamma               : {cfg.gamma}")
    if hasattr(cfg, "termination_penalty"):
        print(f"    termination_penalty : {cfg.termination_penalty}")
        print(f"    termination_coef    : {cfg.termination_coef}")
        print(f"    termination_entropy : {cfg.termination_entropy_coef}")
        print(f"    value_coef          : {cfg.value_coef}")
        print(f"    option_value_coef   : {cfg.option_value_coef}")
        if hasattr(cfg, "baseline_coef"):
            print(f"    baseline_coef       : {cfg.baseline_coef}")
        if hasattr(cfg, "intra_option_coef"):
            print(f"    intra_option_coef   : {cfg.intra_option_coef}")
            print(f"    selector_coef       : {cfg.selector_coef}")
            print(f"    local_option_value  : {cfg.local_option_value_coef}")
            print(f"    action_baseline     : {cfg.action_baseline_coef}")
            print(f"    option_baseline     : {cfg.option_baseline_coef}")
            print(f"    option_entropy      : {cfg.option_entropy_coef}")
            print(
                "    option_balance      : "
                f"{cfg.option_balance_coef} -> "
                f"{cfg.option_balance_final_coef}"
            )
            print(f"    attention_diversity : {cfg.attention_diversity_coef}")
            print(f"    attention_temporal  : {cfg.attention_temporal_coef}")
            print(
                "    initial_termination : "
                f"{cfg.initial_termination_probability}"
            )
            if (
                cfg.termination_prior_coef == 0.0
                and cfg.termination_prior_final_coef == 0.0
            ):
                print("    termination_prior   : disabled")
            else:
                print(
                    "    termination_prior   : "
                    f"p={cfg.termination_prior_probability}, "
                    f"coef={cfg.termination_prior_coef} -> "
                    f"{cfg.termination_prior_final_coef}"
                )
            print(
                "    learned_options     : "
                f"{cfg.num_options} continuous wheel policies"
            )
            print(
                "    action_log_std      : "
                f"{cfg.initial_log_std} (one learned pair per option)"
            )
            print(
                "    option_exploration  : "
                f"epsilon={cfg.option_epsilon_start} -> "
                f"{cfg.option_epsilon_final} "
                f"({cfg.option_epsilon_schedule}, first "
                f"{100.0 * cfg.option_epsilon_decay_fraction:g}% of training)"
            )
            print(f"    actor_learning_rate : {cfg.actor_lr}")
            print(f"    actor_max_grad_norm : {cfg.actor_max_grad_norm}")
            print(f"    target_kl           : {cfg.target_kl}")
            print(f"    adaptive_actor_lr   : {cfg.adaptive_actor_lr}")
            print(
                "    actor_lr_scale      : "
                f"min={cfg.actor_lr_scale_min}, "
                f"decay={cfg.actor_lr_decay_factor}, "
                f"recovery={cfg.actor_lr_recovery_factor}"
            )
            print(f"    fused_optimizer     : {cfg.fused_optimizer}")
            print(f"    matmul_precision    : {cfg.matmul_precision}")
    print(f"  Network")
    print(f"    hidden_units        : {cfg.hidden_dim}")
    print(f"    num_layers          : {cfg.num_layers}")
    print(f"    critic_hidden       : {cfg.critic_hidden_dim}")
    print(f"    critic_layers       : {cfg.critic_num_layers}")
    print(f"    critic_heads        : {cfg.critic_num_heads}")
    if hasattr(cfg, "option_hidden_dim"):
        print(f"    option_hidden       : {cfg.option_hidden_dim}")
        print(f"    option_layers       : {cfg.option_num_layers}")
        if getattr(cfg, "linear_intra_options", False):
            print("    actor_mode          : OC2-nano (affine wheels on attended sensors)")
            print("    motor_hidden_layers : 0 (option_hidden/layers configure Q/beta)")
        elif getattr(cfg, "reactive_intra_options", False):
            print("    actor_mode          : OC2-mini (reactive masks and wheel policies)")
        if getattr(cfg, "reactive_intra_options", False):
            print("    recurrent_outputs   : option values and termination only")
    if hasattr(cfg, "num_options"):
        option_label = (
            "learned_options"
            if trainer_type == "learned_option_critic"
            else "fixed_options"
        )
        print(f"    {option_label:20s}: {cfg.num_options}")
    if cfg.recurrent:
        print(f"    memory_size         : {cfg.memory_size} ({cfg.memory_size // 2} LSTM units)")
        if hasattr(cfg, "option_memory_size"):
            print(
                f"    option_memory       : {cfg.option_memory_size} "
                f"({cfg.option_memory_size // 2} LSTM units/option)"
            )
        print(f"    sequence_length     : {cfg.sequence_length}")
    print(f"  Training")
    print(f"    seed                 : {cfg.seed}")
    print(f"    max_steps           : {cfg.total_timesteps:,}")
    if cfg.buffer_size_hint:
        print(f"    buffer_size         : {cfg.buffer_size_hint:,} (ML-Agents reference target)")
    print(f"    time_horizon        : {cfg.horizon}")
    print(f"    decision_period     : {cfg.decision_period}")
    print(f"    checkpoint_interval : {cfg.checkpoint_interval:,}")
    print(f"    summary_freq        : {cfg.summary_freq:,}")
    if cfg.reward_strength != 1.0:
        print(f"    reward_strength     : {cfg.reward_strength}")
    if env_ov:
        print(f"  Environment overrides")
        for k, v in env_ov.items():
            print(f"    {k:22s}: {v}")
    print(f"{sep}\n")
