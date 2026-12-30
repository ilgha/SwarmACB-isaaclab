#!/usr/bin/env python3
"""Train shared reactive or recurrent options, or adapt a frozen library.

The coordinator is CPU-only; spawned headless Isaac workers own task simulators
and compute gradients. Shared Adam state exists exactly once, here.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import multiprocessing as mp
from pathlib import Path
import time

from _oc3_config import resolve
from _oc3_runtime import Worker, agents_module


SCHEMA = 1


def parser(oc4=False):
    result = argparse.ArgumentParser(description=__doc__)
    if oc4:
        result.add_argument("--option-selector", choices=("epsilon_soft", "ppo"),
                            help="Private manager: epsilon-soft local Q or categorical PPO")
        result.add_argument("--warmup-rounds", type=int)
        result.add_argument("--joint-rounds", type=int)
        result.add_argument("--archive-rounds", type=int)
        result.add_argument("--fixed-option-steps", type=int, help="0: learned termination, N: reselect every N decisions")
        result.set_defaults(oc4=True)
    result.add_argument("--fast-env", action="store_true", help="Replay headless kinematic ticks on CUDA")
    result.add_argument("--config", default="configs/OC4_cyclamen.yaml" if oc4 else "configs/OC3_cyclamen.yaml")
    result.add_argument("--missions", nargs="+", help="Subset of named mission configs")
    result.add_argument("--exclude", nargs="+", help="Held-out mission(s)")
    result.add_argument("--steps-per-mission", type=int)
    result.add_argument("--num_envs", type=int, help="Environments per mission")
    result.add_argument("--rollout-steps", type=int)
    result.add_argument("--deadline-mode", choices=("interrupted", "terminal"))
    result.add_argument("--seed", type=int, default=0)
    result.add_argument("--device", default="cuda:0")
    result.add_argument("--headless", action="store_true", help="Accepted for HPC compatibility; always headless")
    result.add_argument("--log_dir")
    result.add_argument("--checkpoint_dir")
    result.add_argument("--checkpoint", help="Resume a completed-round training bundle")
    result.add_argument("--resume-latest", action="store_true",
                        help="Resume the latest bundle if present, otherwise start a fresh campaign")
    result.add_argument("--stop-after-rounds", type=int,
                        help="Checkpoint and stop after this many new rounds (smoke/profiling runs)")
    result.add_argument("--value-normalization", choices=("none", "popart"),
                        help="Override mission value normalization for a controlled ablation")
    result.add_argument("--gradient-clipping", choices=("joint", "separate"),
                        help="joint reproduces OC2; separate clips shared/private actor groups independently")
    result.add_argument("--transfer", help="Freeze an exported library and learn one unseen mission")
    result.add_argument("--dry-run", action="store_true", help="Validate and print the campaign without Isaac")
    return result


def broadcast(workers, command, **kwargs):
    for worker in workers:
        worker.send(command, **kwargs)
    return [worker.receive() for worker in workers]


def atomic_save(value, path):
    import torch
    path = Path(path)
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def validate_transfer(data, targets, contract, architecture=None, family="oc3"):
    if data.get("schema") != SCHEMA or data.get("kind") != f"{family}_library":
        raise ValueError(f"--transfer requires an exported {family.upper()} option library")
    if data.get("observation_contract") != contract:
        raise ValueError("Frozen library observation/action contract mismatch")
    if architecture is not None and data.get("library_architecture", "reactive") != architecture:
        raise ValueError("Frozen library architecture differs from the target configuration")
    if set(targets) & set(data["training_missions"]):
        raise ValueError("Held-out transfer target was already used to train this library")


def main(argv=None, *, oc4=False):
    import torch
    from torch.utils.tensorboard import SummaryWriter
    args = parser(oc4).parse_args(argv)
    family = "oc4" if oc4 else "oc3"
    tag = family.upper()
    if args.stop_after_rounds is not None and args.stop_after_rounds <= 0:
        raise ValueError("--stop-after-rounds must be positive")
    if args.resume_latest and (args.checkpoint or args.transfer):
        raise ValueError("--resume-latest cannot be combined with --checkpoint or --transfer")
    if args.checkpoint and args.transfer:
        raise ValueError("Resume a saved campaign or start frozen transfer, not both")
    torch.set_num_threads(1)
    config, specs, manifest, fingerprint, log_dir, checkpoint_dir = resolve(args.config, args)
    meta = agents_module("meta_schedule").MetaSchedule(**config["meta"]) if oc4 else None
    revision = agents_module("network_config").source_revision()
    networks = agents_module("multi_mission_networks")
    training = agents_module("learned_option_critic_trainer")
    cpu_tree = agents_module("multi_mission_trainer").cpu_tree
    cfg = training.LearnedOptionCriticConfig(**specs[0]["trainer"])
    torch.manual_seed(args.seed)
    library = networks.SharedOptionLibrary(networks.make_actor(
        cfg, private_manager=oc4, fixed_option_steps=meta.fixed_option_steps if meta else 0,
    ))
    latest = checkpoint_dir / f"{family}_latest.pt"
    if args.resume_latest and latest.is_file():
        args.checkpoint = str(latest)
    frozen = bool(args.transfer)
    source_missions = [spec["name"] for spec in specs]
    source_cfg = asdict(cfg)
    pretraining = None
    resume = None
    if args.transfer:
        transfer = torch.load(args.transfer, map_location="cpu", weights_only=False)
        validate_transfer(transfer, source_missions, networks.OBSERVATION_CONTRACT, library.architecture, family)
        library.load_state_dict(transfer["library"], strict=True)
        source_missions = transfer["training_missions"]
        source_cfg = transfer["source_config"]
        pretraining = transfer.get("pretraining")
    if args.checkpoint:
        resume = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if resume.get("schema") != SCHEMA or resume.get("kind") != f"{family}_training":
            raise ValueError(f"Not an {tag} training bundle")
        if resume["fingerprint"] != fingerprint:
            raise ValueError("Resume configuration differs from the saved campaign")
        if resume.get("library_architecture", "reactive") != library.architecture:
            raise ValueError("Resume library architecture differs")
        library.load_state_dict(resume["library"], strict=True)
        frozen = resume["frozen"]
        source_missions = resume["source_missions"]
        source_cfg = resume["source_config"]
        pretraining = resume.get("pretraining")
    if oc4 and (len(specs) == 1) != frozen:
        raise ValueError("OC4 needs multiple source missions or a frozen library for one target")
    if frozen:
        library.freeze()
    print(json.dumps({
        "missions": [s["name"] for s in specs], "library_options": cfg.num_options,
        "library_architecture": library.architecture,
        **({"meta": config["meta"], "source_missions": source_missions,
            "option_selector": config["option_selector"]} if oc4 else {}),
        "fast_env": args.fast_env,
        "learning": specs[0].get("learning", {"value_normalization": "none"}),
        "steps_per_mission": cfg.total_timesteps,
        "aggregate_steps": cfg.total_timesteps * len(specs),
        "envs_per_mission": manifest["num_envs"], "frozen_library": frozen,
        "log_dir": str(log_dir), "checkpoint_dir": str(checkpoint_dir),
    }, indent=2), flush=True)
    if args.dry_run:
        return 0
    final_outputs = [checkpoint_dir / f"{family}_final.pt", checkpoint_dir / "option_library.pt"]
    final_outputs.extend(checkpoint_dir / spec["name"] / "option_critic_2_final.pt" for spec in specs)
    if resume and resume["progress"] >= cfg.total_timesteps and all(path.is_file() for path in final_outputs):
        print(f"[{tag}] Campaign already completed; nothing to resume.", flush=True)
        return 0
    if not args.checkpoint and ((log_dir / "campaign.json").exists() or latest.exists()
                                or (checkpoint_dir / "option_library.pt").exists()):
        raise ValueError("Campaign already exists; use --checkpoint or new output directories")
    log_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    (log_dir / "campaign.json").write_text(json.dumps({
        **manifest, "fingerprint": fingerprint, "frozen": frozen, "revision": revision,
        "fast_env": args.fast_env,
        "source_missions": source_missions,
        **({"pretraining": pretraining} if oc4 and frozen else {}),
        "resume_semantics": "weights/optimizers/RNG/counters restored; fresh simulator episodes",
    }, indent=2), encoding="utf-8")
    optimizer = None if frozen else torch.optim.Adam(library.parameters(), lr=cfg.actor_lr, eps=cfg.adam_eps)
    if resume and optimizer is not None:
        optimizer.load_state_dict(resume["library_optimizer"])
    version = resume["version"] if resume else 0
    # The worker version also counts manager-only commits. Only Adam steps
    # on the shared parameters count towards a library's training history.
    shared_updates = resume.get("shared_updates", 0) if resume else 0
    round_index = resume["round"] if resume else 0
    progress = resume["progress"] if resume else 0
    writer = SummaryWriter(str(log_dir / "shared"), purge_step=progress * len(specs) + 1 if resume else None)
    workers = []
    started = time.monotonic()
    starting_round = round_index
    diagnostic_interval = specs[0].get("learning", {}).get("gradient_diagnostics_interval", 0)

    def checkpoint(final=False):
        checkpoint_started = time.monotonic()
        states = broadcast(workers, "snapshot")
        origin = pretraining if frozen else {
            "missions": source_missions, "seed": args.seed, "revision": revision,
            "fingerprint": fingerprint, "steps_per_mission": progress,
            "shared_updates": shared_updates, "meta": config.get("meta"),
        }
        bundle = {
            "schema": SCHEMA, "kind": f"{family}_training", "fingerprint": fingerprint,
            "revision": revision,
            "manifest": manifest, "frozen": frozen, "library": cpu_tree(library.state_dict()),
            "library_optimizer": cpu_tree(optimizer.state_dict()) if optimizer else None,
            "missions": {w.name: state for w, state in zip(workers, states)},
            "round": round_index, "version": version, "progress": progress,
            **({"shared_updates": shared_updates, "pretraining": origin} if oc4 else {}),
            "source_missions": source_missions, "source_config": source_cfg,
            "library_architecture": library.architecture,
        }
        atomic_save(bundle, latest)
        atomic_save(bundle, checkpoint_dir / (f"{family}_final.pt" if final else f"{family}_round_{round_index:08d}.pt"))
        artifact = {
            "schema": SCHEMA, "kind": f"{family}_library", "library": cpu_tree(library.state_dict()),
            "revision": revision,
            "training_missions": source_missions, "source_config": source_cfg,
            "observation_contract": networks.OBSERVATION_CONTRACT,
            "library_version": origin["shared_updates"] if oc4 and origin else version,
            **({"pretraining": origin} if oc4 else {}),
            "library_architecture": library.architecture,
        }
        atomic_save(artifact, checkpoint_dir / "option_library.pt")
        if meta and (final or meta.archive_due(round_index, frozen)):
            folder = checkpoint_dir / "archive" / f"step_{progress:09d}"
            folder.mkdir(parents=True, exist_ok=True)
            atomic_save(artifact, folder / "option_library.pt")
            for worker in workers:
                worker.send("export", path=str(folder / worker.name / "option_critic_2_final.pt"))
                worker.receive()
        numbered = sorted(checkpoint_dir.glob(f"{family}_round_*.pt"))
        for old in numbered[:-config["keep_checkpoints"]]:
            old.unlink()
        print(f"[{tag}] Checkpoint: {latest}", flush=True)
        writer.add_scalar("Timing/Checkpoint Seconds", time.monotonic() - checkpoint_started,
                          progress * len(specs))

    try:
        context = mp.get_context("spawn")
        for spec in specs:
            print(f"[{tag}] Starting {spec['name']}; log: {spec['trainer']['log_dir']}/worker.log", flush=True)
            worker = Worker(context, dict(spec, fast_env=args.fast_env), cpu_tree(library.state_dict()), frozen, args.device,
                            config["worker_threads"], config["worker_timeout_s"])
            workers.append(worker)
            if not worker.receive().get("ready"):
                raise RuntimeError("Worker did not complete initialization")
            if resume:
                worker.send("restore", state=resume["missions"][worker.name])
                worker.receive()
        while progress < cfg.total_timesteps:
            round_started = time.monotonic()
            remaining = (cfg.total_timesteps - progress) // (manifest["num_envs"] * 20)
            steps = min(cfg.horizon, remaining)
            warmup = bool(meta and not frozen and meta.warmup(round_index))
            phase = "transfer" if frozen else "warmup" if warmup else "joint"
            print(f"[{tag}] Round {round_index + 1}: collecting {steps} decisions/env/mission ({phase})", flush=True)
            collected = broadcast(workers, "collect", steps=steps, version=version)
            collection_seconds = time.monotonic() - round_started
            update_started = time.monotonic()
            if len({item["step"] for item in collected}) != 1:
                raise RuntimeError("Mission sample counts diverged")
            batches = min(item["batches"] for item in collected)
            train_library = not frozen and not warmup
            if meta and any(bool(item["metrics"]["library_frozen"]) == train_library for item in collected):
                raise RuntimeError("Coordinator and workers disagree on library freeze state")
            if train_library:
                for group in optimizer.param_groups:
                    group["lr"] = collected[0]["library_lr"] if meta else collected[0]["actor_lr"]
            actor_stopped = False
            gradient_norms = []
            for _epoch in range(cfg.num_epochs):
                broadcast(workers, "epoch")
                for _batch in range(batches):
                    replies = broadcast(workers, "gradients", version=version)
                    if any(reply["version"] != version for reply in replies):
                        raise RuntimeError("Worker supplied a stale shared gradient")
                    if diagnostic_interval and round_index % diagnostic_interval == 0 and _epoch == 0 and _batch == 0:
                        alignment = networks.gradient_alignment([reply["gradients"] for reply in replies])
                        for key, value in alignment.items():
                            parts = key.split("/")
                            label = "/".join([parts[0], *[workers[int(i)].name for i in parts[1:]]])
                            writer.add_scalar(f"Shared Gradients/{label}", value,
                                              collected[0]["step"] * len(workers))
                    actor_stopped |= any(reply["stop_actor"] for reply in replies)
                    if not actor_stopped:
                        if train_library:
                            optimizer.zero_grad(set_to_none=True)
                            networks.average_gradients(library, [reply["gradients"] for reply in replies])
                            norm = torch.nn.utils.clip_grad_norm_(library.parameters(), cfg.actor_max_grad_norm, error_if_nonfinite=True)
                            gradient_norms.append(float(norm))
                            optimizer.step()
                            shared_updates += 1
                        version += 1
                    broadcast(workers, "commit", apply_actor=not actor_stopped,
                              library_state=cpu_tree(library.state_dict()) if train_library else None, version=version)
            metrics = broadcast(workers, "finish")
            update_seconds = time.monotonic() - update_started
            progress = collected[0]["step"]
            round_index += 1
            total = progress * len(workers)
            writer.add_scalar(f"{tag}/Per Mission Decisions", progress, total)
            writer.add_scalar(f"{tag}/Global Actor Early Stop", int(actor_stopped), total)
            writer.add_scalar(f"{tag}/Shared Gradient Norm", sum(gradient_norms) / max(1, len(gradient_norms)), total)
            if meta:
                writer.add_scalar("OC4/Library Updates", len(gradient_norms), total)
                writer.add_scalar("OC4/Cumulative Library Updates", shared_updates, total)
                writer.add_scalar("OC4/Frozen Transfer", int(frozen), total)
                writer.add_scalar("OC4/Library LR", collected[0]["library_lr"] if train_library else 0, total)
                writer.add_scalar("OC4/Cycle", metrics[0]["cycle"], total)
                writer.add_scalar("OC4/Warmup", int(warmup), total)
            writer.add_scalar("Timing/Collection Seconds", collection_seconds, total)
            writer.add_scalar("Timing/Update And IPC Seconds", update_seconds, total)
            writer.add_scalar("Timing/Round Seconds", time.monotonic() - round_started, total)
            writer.flush()
            scores = ", ".join(
                f"{w.name}={m['episode_return']:.2f}" if "episode_return" in m
                else f"{w.name}=no completed episode" for w, m in zip(workers, metrics)
            )
            print(f"[{tag}] round={round_index} per_mission={progress:,} aggregate={total:,} "
                  f"returns({scores}) actor_stop={actor_stopped} elapsed={time.monotonic()-started:.0f}s", flush=True)
            if args.stop_after_rounds and round_index - starting_round >= args.stop_after_rounds:
                break
            if progress < cfg.total_timesteps and (round_index % config["checkpoint_rounds"] == 0
                                                  or (meta and meta.archive_due(round_index, frozen))):
                checkpoint()
        if progress < cfg.total_timesteps:
            checkpoint()
            print(f"[{tag}] Stopped at a completed round; use --resume-latest with the same config and paths.", flush=True)
            return 0
        checkpoint(final=True)
        for worker in workers:
            worker.send("export", path=str(checkpoint_dir / worker.name / "option_critic_2_final.pt"))
            worker.receive()
        print(f"[{tag}] Complete. Mission exports are compatible with play.py; resume from the {tag} bundle.", flush=True)
    finally:
        for worker in workers:
            worker.close()
        writer.close()
    return 0


if __name__ == "__main__":
    mp.freeze_support()
    raise SystemExit(main())
