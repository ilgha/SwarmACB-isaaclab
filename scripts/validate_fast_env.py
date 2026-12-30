"""Compare headless CUDA replay to IsaacLab, including two automatic resets.

Run once per process, e.g. python scripts/validate_fast_env.py Foraging --continuous
"""

import argparse
import sys
import time


def trajectory(env, actions):
    e = env.unwrapped
    torch.manual_seed(132)
    env.reset()
    agents = e.cfg.possible_agents
    first = agents[0]
    trace = []
    for action in actions:
        obs, rewards, terminated, truncated, _ = env.step(dict(zip(agents, action.unbind(1))))
        state = {
            "obs": torch.stack([obs[a] for a in agents], dim=1),
            "reward": rewards[first], "terminal": terminated[first], "timeout": truncated[first],
            "pos": e.agent_pos, "yaw": e.agent_yaw, "clock": e.episode_length_buf,
            "score": e._episode_group_reward, "left": e._cached_left_vel, "right": e._cached_right_vel,
            **e._sensor_cache,
        }
        if hasattr(e, "_has_food"):
            state.update(food=e._has_food, nest=e._prev_in_nest)
        if e.cfg.discrete_actions:
            state.update({k: v for k, v in vars(e.behavior_modules).items() if torch.is_tensor(v)})
        if (len(trace) + 1) % e.max_episode_length == 0:
            state.update(completed=e.completed_group_reward, critic=e.completed_terminal_critic_state,
                         policy=e.completed_terminal_policy_observations)
        trace.append({key: value.clone() for key, value in state.items()})
    return trace, torch.cuda.get_rng_state(e.device)


def benchmark(env, actions):
    agents = env.unwrapped.cfg.possible_agents
    env.reset()
    inputs = [dict(zip(agents, a.unbind(1))) for a in actions]
    torch.cuda.synchronize()
    start = time.perf_counter()
    for action in inputs:
        env.step(action)
    torch.cuda.synchronize()
    return (time.perf_counter() - start) * 1000 / len(actions)


def check(env):
    from _fast_env import FastTrainingEnv

    e = env.unwrapped
    e.capture_terminal_policy_observations = True
    size = (2 * e.max_episode_length + 5, e.num_envs, len(e.cfg.possible_agents))
    torch.manual_seed(13)
    if e.cfg.discrete_actions:
        actions = torch.randint(6, (*size, 1), device=e.device)
    else:
        actions = torch.rand(*size, 2, device=e.device) * 2 - 1
    reference, rng = trajectory(env, actions)
    normal_ms = benchmark(env, actions)
    fast = FastTrainingEnv(env)
    actual, fast_rng = trajectory(fast, actions)
    assert fast.graph is not None
    for tick, (expected, observed) in enumerate(zip(reference, actual), start=1):
        torch.testing.assert_close(observed, expected, rtol=0, atol=0,
                                   msg=lambda msg: f"tick {tick}: {msg}")
    assert torch.equal(rng, fast_rng), "CUDA RNG state changed"
    fast_ms = benchmark(fast, actions)
    print(f"PASS {options.mission} continuous={options.continuous} ticks={len(actions)}: "
          f"exact match; IsaacLab {normal_ms:.2f} ms/tick, replay {fast_ms:.2f} ms/tick "
          f"({normal_ms / fast_ms:.2f}x including resets)", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mission", choices=("XOR", "Homing", "Foraging", "Sheltering", "DirGate"))
    parser.add_argument("--continuous", action="store_true")
    options = parser.parse_args()
    sys.argv[1:] = ["--headless", "--config", f"configs/{options.mission}_cyclamen.yaml"]
    import train
    import torch

    try:
        task = train.load_config(train.args.config)[3]["task"]
        cfg = train._resolve_env_cfg(task)
        cfg.seed = 13
        cfg.scene.num_envs = 5
        cfg.episode_length_s = 2.0
        cfg.update_variant("cyclamen")
        if options.continuous:
            cfg.use_continuous_actions(full_observations=True)
        env = train.gym.make(task, cfg=cfg)
        try:
            check(env)
        finally:
            env.close()
    finally:
        train.simulation_app.close()
