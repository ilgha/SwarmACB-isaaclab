"""Paired, full-episode Homing updates without shortening the training schedules."""

import argparse
import csv
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path


CONFIG = "configs/Homing_cyclamen.yaml"
ARMS = {
    "baseline": ("unity", "interrupted"),
    "terminal": ("unity", "terminal"),
    "paper": ("paper", "interrupted"),
}


def digest(*tensors):
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def reseed(n):
    random.seed(n)
    train.np.random.seed(n)
    train.torch.manual_seed(n)


def trial(env, seed, name, args):
    _, _, cfg, _ = train.load_config(CONFIG)
    cfg.critic_profile, deadline = ARMS[name]
    cfg.seed = seed
    tag = f"{args.name}/{name}_{seed}"
    cfg.log_dir = f"runs/{tag}"
    cfg.checkpoint_dir = f"checkpoints/{tag}"
    path = Path(cfg.checkpoint_dir)
    path.mkdir(parents=True, exist_ok=False)
    scene = env.unwrapped
    scene.cfg.deadline_mode = deadline
    reseed(seed)
    trainer = train.POCATrainer(env, cfg)
    trainer.batched_lstm = args.batched_lstm
    try:
        ticks = scene.max_episode_length
        train.validate_episode_clock(ticks, cfg.decision_period, deadline)
        steps = ticks // cfg.decision_period
        batch = trainer.num_envs * trainer.num_agents * steps
        if not (steps <= cfg.horizon and batch > cfg.buffer_size_hint and
                batch * args.updates <= cfg.total_timesteps):
            raise ValueError("This pilot requires a full episode per update and the original budget")
        # Critic initialization consumes different numbers of draws across arms.
        reseed(100000 + seed)
        obs, _ = env.reset()
        for update in range(1, args.updates + 1):
            start = time.perf_counter()
            pose = digest(scene.agent_pos, scene.agent_yaw)
            actor = digest(*trainer.actor.parameters())
            obs = trainer.collect_rollout(obs, steps)
            b = trainer.buffer
            last = steps - 1
            assert b.ptr == steps and b.dones[last].all() and not b.dones[:last].any()
            assert (b.timeouts[last] == int(deadline == "interrupted")).all()
            assert not b.rewards[:last].any()
            diff = b.returns[last] - b.rewards[last]
            train.torch.testing.assert_close(diff, cfg.gamma * b.timeout_values[last])
            row = dict(seed=seed, arm=name, update=update, decisions=trainer.global_step,
                       pose=pose, actor_before=actor, trajectory=digest(
                           b.obs[:steps], b.actions[:steps], b.rewards[:steps]),
                       score=b.rewards[last].mean().item(),
                       target_shift=diff.mean().item(), abs_shift=diff.abs().mean().item(),
                       advantage_sd=b.advantages[:steps].std().item())
            if update == 1:
                # Preserve the unnormalized signals for exact paired comparisons.
                train.np.savez_compressed(path / "signals.npz",
                                         rewards=b.rewards[last].cpu().numpy(),
                                         returns=b.returns[:steps].cpu().numpy(),
                                         advantages=b.advantages[:steps].cpu().numpy())
            metrics = trainer.update()
            for k in ("value_loss", "baseline_loss", "policy_loss", "entropy"):
                row[k] = float(metrics[k])
            if not all(math.isfinite(v) for v in row.values() if isinstance(v, float)):
                raise ValueError(f"Nonfinite result: {row}")
            row.update(actor_after=digest(*trainer.actor.parameters()), lr=trainer.current_lr,
                       seconds=round(time.perf_counter() - start, 2))
            for key, value in row.items():
                if isinstance(value, float):
                    trainer.writer.add_scalar(f"Pilot/{key}", value, trainer.global_step)
            trainer.writer.flush()
            if update == args.updates or trainer.global_step % cfg.checkpoint_interval == 0:
                trainer.save_checkpoint(path / f"poca_{trainer.global_step}.pt")
            yield row
    finally:
        trainer.writer.close()


def main(args, output):
    _, variant, cfg, overrides = train.load_config(CONFIG)
    task = overrides.pop("task")
    scene = train._resolve_env_cfg(task)
    scene.seed = args.seeds[0]
    scene.update_variant(variant)
    scene.scene.num_envs = overrides.pop("num_envs")
    for key, value in overrides.items():
        setattr(scene, key, value)
    details = dict(vars(args), arms=ARMS, config=CONFIG, schedule_budget=cfg.total_timesteps,
                   torch=train.torch.__version__, gpu=train.torch.cuda.get_device_name())
    (output / "protocol.json").write_text(json.dumps(details, indent=2))
    env = train.gym.make(task, cfg=scene)
    if args.fast_env:
        from _fast_env import FastTrainingEnv
        env = FastTrainingEnv(env)
    try:
        with (output / "updates.csv").open("x", newline="") as stream:
            writer = None
            for seed in args.seeds:
                reference = None
                for name in ARMS:
                    print(f"[Pilot] Starting {name} seed={seed}", flush=True)
                    for row in trial(env, seed, name, args):
                        if writer is None:
                            writer = csv.DictWriter(stream, fieldnames=row)
                            writer.writeheader()
                        writer.writerow(row)
                        stream.flush()
                        print("[Pilot]", json.dumps(row), flush=True)
                        if row["update"] == 1:
                            key = (row["actor_before"], row["pose"], row["trajectory"])
                            if reference is not None and key != reference:
                                raise RuntimeError(f"Unmatched first rollout: {key} vs {reference}")
                            reference = key
        print("[Pilot] All runs complete.", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fast-env", action="store_true")
    parser.add_argument("--batched-lstm", action="store_true")
    parser.add_argument("--name", required=True, help="New experiment name under analysis, runs and checkpoints")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    parser.add_argument("--updates", type=int, default=1, help="Full episodes per parallel environment")
    args = parser.parse_args()
    if (args.updates < 1 or len(set(args.seeds)) != len(args.seeds) or
            not args.name or Path(args.name).name != args.name or args.name == ".."):
        parser.error("Provide a new directory name, unique seeds and positive update count")
    output = Path("analysis") / args.name
    if any((Path(p) / args.name).exists() for p in ("analysis", "runs", "checkpoints")):
        parser.error("Choose a fresh --name to keep existing results intact")
    output.mkdir(parents=True)
    sys.argv[1:] = ["--config", CONFIG, "--headless"]
    import train

    try:
        main(args, output)
    finally:
        train.simulation_app.close()
