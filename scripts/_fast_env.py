"""CUDA replay for the synchronous, purely kinematic SwarmACB training tasks."""

import torch


class FastTrainingEnv:
    """Replay the original mission kernels between ordinary IsaacLab resets.

    No physics bodies drive the robots. Only the kinematic tensors participate
    in training. The Kit clock and scene are NOT stepped on replayed ticks.
    """

    def __init__(self, env):
        from SwarmACB_isaac.tasks.direct.missions.directional_gate.directional_gate_env import DirectionalGateEnv

        self.env = env
        self.spec = getattr(env, "spec", None)
        e = self.unwrapped = env.unwrapped
        if (not isinstance(e, DirectionalGateEnv) or type(e)._get_dones is not DirectionalGateEnv._get_dones
                or torch.device(e.device).type != "cuda" or e.sim.has_gui() or e.sim.has_rtx_sensors()
                or e.cfg.decimation != 1 or e.cfg.events or e.cfg.action_noise_model
                or e.cfg.observation_noise_model or getattr(e, "evaluation_replicas", None)):
            raise ValueError("--fast-env requires headless CUDA SwarmACB training without events, cameras or noise models")
        self.agents = e.cfg.possible_agents
        self.graph = None
        self._warmup = 3
        self._tick = 0
        self._turns = None
        if e.cfg.discrete_actions:
            self._turns = torch.zeros(3, e.num_envs, len(self.agents), device=e.device, dtype=torch.long)
        print("[Train] Headless CUDA graph replay enabled; IsaacLab handles episode boundaries.", flush=True)

    def close(self):
        self.env.close()

    def reset(self, **kwargs):
        result = self.env.reset(**kwargs)
        self._tick = 0
        if self.graph is not None:
            self._bind_state()
        return result

    def _bind_state(self):
        # Mission code replaces some tensors (including after a full reset).
        # Return those results to the fixed input addresses used by replay.
        for owner, name, target in self._state:
            source = getattr(owner, name)
            if source is not target:
                target.copy_(source)
                setattr(owner, name, target)
        e = self.unwrapped
        for name, target in self._sensors.items():
            target.copy_(e._sensor_cache[name])
        e._sensor_cache = self._sensors

    def _capture(self, actions):
        e = self.unwrapped
        b = e.behavior_modules
        self._actions = torch.empty_like(actions, memory_format=torch.contiguous_format)
        names = ("agent_pos", "agent_yaw", "prev_ground_color", "_cached_left_vel", "_cached_right_vel",
                 "_has_food", "_prev_in_nest")
        self._state = [(e, key, getattr(e, key)) for key in names if hasattr(e, key)]
        if self._turns is not None:
            self._state.extend((b, key, value) for key, value in vars(b).items() if torch.is_tensor(value))
        self._sensors = e._sensor_cache
        inputs = dict(zip(self.agents, self._actions.unbind(1)))
        self.graph = torch.cuda.CUDAGraph()
        b._scenario_turns = self._turns
        try:
            with torch.cuda.graph(self.graph):
                e._pre_physics_step(inputs)
                e._apply_action()
                e.episode_length_buf.add_(1)
                e.reset_buf.zero_()
                self._reward = e._get_rewards()[self.agents[0]]
                obs = e._get_observations()
                self._obs = torch.stack([obs[a] for a in self.agents], dim=1)
                self._bind_state()
        finally:
            b._scenario_turns = None

    @torch.no_grad()
    def step(self, actions):
        e = self.unwrapped
        self._tick += 1
        if self._warmup or self._tick == e.max_episode_length:
            result = self.env.step(actions)
            self._warmup = max(0, self._warmup - 1)
            if self._tick == e.max_episode_length:
                self._tick = 0
                if self.graph is not None:
                    self._bind_state()
            return result

        tensors = [actions[a] for a in self.agents]
        if self.graph is None:
            with torch.cuda.device(e.device):
                self._capture(torch.stack(tensors, dim=1))
        torch.stack(tensors, dim=1, out=self._actions)
        if self._turns is not None:
            sensors = e._sensor_cache
            e.behavior_modules.prepare_graph_turns(
                self._turns, self._actions.squeeze(-1), sensors["prox_value"], sensors["prox_angle"],
            )
        self.graph.replay()
        e._sim_step_counter += 1
        e.common_step_counter += 1
        # Caller may retain outputs across subsequent steps.
        e.obs_dict = dict(zip(self.agents, self._obs.clone().unbind(1)))
        e.reward_dict = dict.fromkeys(self.agents, self._reward.clone())
        e.terminated_dict = dict.fromkeys(self.agents, torch.zeros_like(e.reset_buf, dtype=torch.bool))
        e.time_out_dict = dict.fromkeys(self.agents, torch.zeros_like(e.reset_buf, dtype=torch.bool))
        return e.obs_dict, e.reward_dict, e.terminated_dict, e.time_out_dict, e.extras
