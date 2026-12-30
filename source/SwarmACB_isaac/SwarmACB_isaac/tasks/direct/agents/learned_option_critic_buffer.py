# Copyright (c) 2025 SwarmACB Project
# SPDX-License-Identifier: BSD-3-Clause

"""Rollout storage for learned-option collective Option-Critic."""

from __future__ import annotations

import torch

from .sequence_batches import sequence_batches


class LearnedOptionRolloutBuffer:
    """Recurrent rollout storage for primitive and option-level objectives."""

    def __init__(
        self,
        horizon: int,
        num_envs: int,
        num_agents: int,
        obs_dim: int,
        state_dim: int,
        act_dim: int,
        memory_size: int,
        critic_memory_size: int,
        gamma: float,
        lam: float,
        device: torch.device | str,
        num_options: int = 6,
    ):
        self.horizon = int(horizon)
        self.num_envs = int(num_envs)
        self.num_agents = int(num_agents)
        self.obs_dim = int(obs_dim)
        self.state_dim = int(state_dim)
        self.act_dim = int(act_dim)
        self.num_options = int(num_options)
        self.memory_size = int(memory_size)
        self.critic_memory_size = int(critic_memory_size)
        self.gamma = float(gamma)
        self.lam = float(lam)
        self.device = device

        time, envs, agents = self.horizon, self.num_envs, self.num_agents
        self.obs = torch.zeros(time, envs, agents, obs_dim, device=device)
        self.next_obs = torch.zeros_like(self.obs)
        self.critic_states = torch.zeros(
            time, envs, agents, state_dim, device=device,
        )
        self.next_critic_states = torch.zeros_like(self.critic_states)

        self.options = torch.zeros(
            time, envs, agents, dtype=torch.long, device=device,
        )
        self.next_options = torch.zeros_like(self.options)
        self.next_option_probs = torch.zeros(
            time, envs, agents, self.num_options, device=device,
        )
        self.next_options_valid = torch.zeros(
            time, envs, dtype=torch.bool, device=device,
        )
        self.option_log_probs = torch.zeros(time, envs, agents, device=device)
        self.local_option_values = torch.zeros(time, envs, agents, device=device)
        self.option_masks = torch.zeros(time, envs, agents, device=device)
        self.beta_probs = torch.zeros(time, envs, agents, device=device)
        self.termination_options = torch.zeros(
            time, envs, agents, dtype=torch.long, device=device,
        )
        self.termination_valid = torch.zeros(time, envs, agents, device=device)

        self.actions = torch.zeros(
            time, envs, agents, act_dim, device=device,
        )
        self.action_log_probs = torch.zeros_like(self.actions)

        self.rewards = torch.zeros(time, envs, device=device)
        self.dones = torch.zeros(time, envs, device=device)
        self.timeouts = torch.zeros(time, envs, device=device)
        self.timeout_values = torch.zeros(time, envs, device=device)
        self.team_values = torch.zeros(time, envs, device=device)
        self.action_baselines = torch.zeros(time, envs, agents, device=device)
        self.joint_option_values = torch.zeros(time, envs, device=device)
        self.option_baselines = torch.zeros(time, envs, agents, device=device)

        self.memory_h = torch.zeros(
            time, envs, agents, memory_size, device=device,
        )
        self.memory_c = torch.zeros_like(self.memory_h)
        self.next_memory_h = torch.zeros_like(self.memory_h)
        self.next_memory_c = torch.zeros_like(self.memory_h)

        critic_size = self.critic_memory_size
        self.team_memory_h = torch.zeros(
            time, envs, critic_size, device=device,
        )
        self.team_memory_c = torch.zeros_like(self.team_memory_h)
        self.action_baseline_memory_h = torch.zeros(
            time, envs, agents, critic_size, device=device,
        )
        self.action_baseline_memory_c = torch.zeros_like(
            self.action_baseline_memory_h,
        )
        self.option_joint_memory_h = torch.zeros(
            time, envs, critic_size, device=device,
        )
        self.option_joint_memory_c = torch.zeros_like(
            self.option_joint_memory_h,
        )
        self.next_option_joint_memory_h = torch.zeros_like(
            self.option_joint_memory_h,
        )
        self.next_option_joint_memory_c = torch.zeros_like(
            self.option_joint_memory_h,
        )
        self.option_baseline_memory_h = torch.zeros(
            time, envs, agents, critic_size, device=device,
        )
        self.option_baseline_memory_c = torch.zeros_like(
            self.option_baseline_memory_h,
        )

        self.returns = torch.zeros(time, envs, device=device)
        self.action_advantages = torch.zeros(
            time, envs, agents, device=device,
        )
        self.option_advantages = torch.zeros_like(self.action_advantages)
        self.ptr = 0

    def reset(self):
        self.ptr = 0

    def add(
        self,
        *,
        obs: torch.Tensor,
        next_obs: torch.Tensor,
        critic_states: torch.Tensor,
        next_critic_states: torch.Tensor,
        options: torch.Tensor,
        option_log_probs: torch.Tensor,
        local_option_values: torch.Tensor,
        option_masks: torch.Tensor,
        beta_probs: torch.Tensor,
        termination_options: torch.Tensor,
        termination_valid: torch.Tensor,
        actions: torch.Tensor,
        action_log_probs: torch.Tensor,
        reward: torch.Tensor,
        done: torch.Tensor,
        timeout: torch.Tensor,
        timeout_value: torch.Tensor,
        team_value: torch.Tensor,
        action_baselines: torch.Tensor,
        joint_option_value: torch.Tensor,
        option_baselines: torch.Tensor,
        memory_h: torch.Tensor,
        memory_c: torch.Tensor,
        next_memory_h: torch.Tensor,
        next_memory_c: torch.Tensor,
        team_memory_h: torch.Tensor,
        team_memory_c: torch.Tensor,
        action_baseline_memory_h: torch.Tensor,
        action_baseline_memory_c: torch.Tensor,
        option_joint_memory_h: torch.Tensor,
        option_joint_memory_c: torch.Tensor,
        next_option_joint_memory_h: torch.Tensor,
        next_option_joint_memory_c: torch.Tensor,
        option_baseline_memory_h: torch.Tensor,
        option_baseline_memory_c: torch.Tensor,
    ):
        if self.ptr >= self.horizon:
            raise RuntimeError("Learned Option-Critic rollout buffer is full")
        t = self.ptr
        self.obs[t] = obs
        self.next_obs[t] = next_obs
        self.critic_states[t] = critic_states
        self.next_critic_states[t] = next_critic_states
        self.options[t] = options.long()
        self.next_options[t].zero_()
        self.next_option_probs[t].zero_()
        self.next_options_valid[t].zero_()
        self.option_log_probs[t] = option_log_probs
        self.local_option_values[t] = local_option_values
        self.option_masks[t] = option_masks
        self.beta_probs[t] = beta_probs
        self.termination_options[t] = termination_options.long()
        self.termination_valid[t] = termination_valid
        self.actions[t] = actions
        self.action_log_probs[t] = action_log_probs
        self.rewards[t] = reward
        self.dones[t] = done
        self.timeouts[t] = timeout
        self.timeout_values[t] = timeout_value
        self.team_values[t] = team_value
        self.action_baselines[t] = action_baselines
        self.joint_option_values[t] = joint_option_value
        self.option_baselines[t] = option_baselines
        self.memory_h[t] = memory_h
        self.memory_c[t] = memory_c
        self.next_memory_h[t] = next_memory_h
        self.next_memory_c[t] = next_memory_c
        self.team_memory_h[t] = team_memory_h
        self.team_memory_c[t] = team_memory_c
        self.action_baseline_memory_h[t] = action_baseline_memory_h
        self.action_baseline_memory_c[t] = action_baseline_memory_c
        self.option_joint_memory_h[t] = option_joint_memory_h
        self.option_joint_memory_c[t] = option_joint_memory_c
        self.next_option_joint_memory_h[t] = next_option_joint_memory_h
        self.next_option_joint_memory_c[t] = next_option_joint_memory_c
        self.option_baseline_memory_h[t] = option_baseline_memory_h
        self.option_baseline_memory_c[t] = option_baseline_memory_c
        self.ptr += 1

    def set_next_options(
        self,
        t: int,
        options: torch.Tensor,
        selector_probs: torch.Tensor,
    ):
        """Record arrival choices, excluding observations from auto-reset episodes."""
        if not 0 <= t < self.ptr:
            raise IndexError(f"No rollout transition at index {t}")
        active = ~self.dones[t].bool()
        self.next_options[t] = torch.where(active[:, None], options, 0)
        self.next_option_probs[t] = torch.where(
            active[:, None, None], selector_probs, 0.0,
        )
        self.next_options_valid[t] = active

    def compute_returns_and_advantages(
        self,
        last_option_value: torch.Tensor,
    ):
        """On-policy lambda returns on the augmented (state, joint option) process."""
        if self.ptr <= 0:
            return

        last = self.ptr - 1
        done_last = self.dones[last]
        boundary_last = self.timeouts[last] * self.timeout_values[last]
        bootstrap_last = torch.where(
            done_last.bool(),
            boundary_last,
            last_option_value,
        )
        self.returns[last] = (
            self.rewards[last] + self.gamma * bootstrap_last
        )
        for t in reversed(range(last)):
            done = self.dones[t]
            continuation = (
                (1.0 - self.lam) * self.joint_option_values[t + 1]
                + self.lam * self.returns[t + 1]
            )
            boundary = self.timeouts[t] * self.timeout_values[t]
            self.returns[t] = self.rewards[t] + self.gamma * (
                torch.where(done.bool(), boundary, continuation)
            )

        targets = self.returns[:self.ptr].unsqueeze(-1)
        self.action_advantages[:self.ptr] = (
            targets - self.action_baselines[:self.ptr]
        )
        self.option_advantages[:self.ptr] = (
            targets - self.option_baselines[:self.ptr]
        )

    def get_sequence_batches(
        self,
        sequence_length: int,
        mini_batch_size: int,
    ):
        """Yield padded focal-agent recurrent minibatches."""
        time = self.ptr
        if time <= 0:
            return
        missing = ~self.dones[:time].bool() & ~self.next_options_valid[:time]
        if missing.any():
            raise RuntimeError("OC2 rollout is missing next-option behavior context")

        for seq in sequence_batches(self, sequence_length, mini_batch_size):
            yield {
                "obs": seq.focal("obs"),
                "next_obs": seq.focal("next_obs"),
                "critic_states": seq.group("critic_states"),
                "next_critic_states": seq.group("next_critic_states"),
                "options": seq.focal("options"),
                "critic_options": seq.group("options"),
                "next_critic_options": seq.group("next_options"),
                "next_option_probs": seq.focal("next_option_probs"),
                "old_option_log_probs": seq.focal("option_log_probs"),
                "old_local_option_values": seq.focal(
                    "local_option_values"
                ),
                "option_masks": seq.focal("option_masks"),
                "termination_options": seq.focal("termination_options"),
                "termination_valid": seq.focal("termination_valid"),
                "actions": seq.focal("actions"),
                "critic_actions": seq.group("actions"),
                "old_action_log_probs": seq.focal("action_log_probs"),
                "action_advantages": seq.focal("action_advantages"),
                "option_advantages": seq.focal("option_advantages"),
                "returns": seq.group("returns"),
                "old_team_values": seq.group("team_values"),
                "old_action_baselines": seq.focal("action_baselines"),
                "old_joint_option_values": seq.group(
                    "joint_option_values",
                ),
                "old_option_baselines": seq.focal("option_baselines"),
                "dones": seq.group("dones"),
                "memory_h": seq.initial_focal("memory_h"),
                "memory_c": seq.initial_focal("memory_c"),
                "next_memory_h": seq.focal("next_memory_h"),
                "next_memory_c": seq.focal("next_memory_c"),
                "team_memory_h": seq.initial_group("team_memory_h"),
                "team_memory_c": seq.initial_group("team_memory_c"),
                "action_baseline_memory_h": seq.initial_focal("action_baseline_memory_h"),
                "action_baseline_memory_c": seq.initial_focal("action_baseline_memory_c"),
                "option_joint_memory_h": seq.initial_group("option_joint_memory_h"),
                "option_joint_memory_c": seq.initial_group("option_joint_memory_c"),
                "next_option_joint_memory_h": seq.group(
                    "next_option_joint_memory_h",
                ),
                "next_option_joint_memory_c": seq.group(
                    "next_option_joint_memory_c",
                ),
                "option_baseline_memory_h": seq.initial_focal("option_baseline_memory_h"),
                "option_baseline_memory_c": seq.initial_focal("option_baseline_memory_c"),
                "focal_agent_ids": seq.agent.contiguous(),
                "loss_mask": seq.valid.float(),
            }
