"""Resolve OC3 and OC4 campaigns from the single-mission configs."""

from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path

import yaml

from _oc3_runtime import agents_module


ALLOWED = {
    "name", "missions", "steps_per_mission", "num_envs_per_mission", "rollout_steps",
    "checkpoint_rounds", "keep_checkpoints", "worker_threads", "worker_timeout_s",
    "reward_scales",
    "library_architecture", "learning",
}
LEARNING_DEFAULTS = {
    "value_normalization": "none", "popart_beta": 0.01, "popart_min_scale": 1.0,
    "gradient_clipping": "joint", "gradient_diagnostics_interval": 0,
}
TASKS = {
    "DirGate": "SwarmACB-DirectionalGate-v0", "XOR": "SwarmACB-XOR-v0",
    "Homing": "SwarmACB-Homing-v0", "Foraging": "SwarmACB-Foraging-v0",
    "Sheltering": "SwarmACB-Sheltering-v0",
}


def resolve(path, args):
    if not 0 <= args.seed < 2**32 - 5045:
        raise ValueError("Seed must remain a valid NumPy seed after mission offsets")
    path = Path(path).resolve()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    oc4 = getattr(args, "oc4", False)
    key = "oc4" if oc4 else "oc3"
    if not isinstance(raw, dict) or set(raw) != {key} or not isinstance(raw[key], dict):
        raise ValueError(f"Expected one top-level {key} configuration")
    config = raw[key]
    allowed = ALLOWED | {"meta", "option_selector"} if oc4 else ALLOWED
    if set(config) - allowed:
        raise ValueError(f"Unknown {key} settings: {set(config) - allowed}")
    required = ALLOWED - {"reward_scales", "library_architecture", "learning"}
    if required - set(config):
        raise ValueError(f"Missing {key} settings: {required - set(config)}")
    architecture = config.get("library_architecture", "reactive")
    if architecture not in ("reactive", "recurrent"):
        raise ValueError("library_architecture must be reactive or recurrent")
    if oc4:
        selector = getattr(args, "option_selector", None) or config.get("option_selector", "epsilon_soft")
        if selector not in ("epsilon_soft", "ppo"):
            raise ValueError("OC4 option_selector must be epsilon_soft or ppo")
        config["option_selector"] = selector
        if architecture != "recurrent" or not isinstance(config.get("meta"), dict):
            raise ValueError("OC4 requires recurrent options and a meta configuration")
        for field in ("warmup_rounds", "joint_rounds", "archive_rounds", "fixed_option_steps"):
            if getattr(args, field, None) is not None:
                config["meta"][field] = getattr(args, field)
        try:
            schedule = agents_module("meta_schedule").MetaSchedule(**config["meta"])
        except TypeError as exc:
            raise ValueError(f"Invalid OC4 meta settings: {exc}") from exc
        config["meta"] = asdict(schedule)
    overrides = config.get("learning", {})
    if not isinstance(overrides, dict) or set(overrides) - set(LEARNING_DEFAULTS):
        raise ValueError(f"Unknown {key} learning settings")
    learning = {**LEARNING_DEFAULTS, **overrides}
    cli_learning = {name: getattr(args, name, None) for name in ("value_normalization", "gradient_clipping")}
    learning.update({name: value for name, value in cli_learning.items() if value is not None})
    if learning["value_normalization"] not in ("none", "popart"):
        raise ValueError("value_normalization must be none or popart")
    if learning["gradient_clipping"] not in ("joint", "separate"):
        raise ValueError("gradient_clipping must be joint or separate")
    beta, scale, interval = (learning[k] for k in
                             ("popart_beta", "popart_min_scale", "gradient_diagnostics_interval"))
    if (type(beta) not in (int, float) or not math.isfinite(beta) or not 0 < beta <= 1
            or type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0
            or type(interval) is not int or interval < 0):
        raise ValueError("Invalid PopArt statistics settings or diagnostic interval")
    missions = config["missions"]
    if not isinstance(missions, dict) or not missions:
        raise ValueError("missions must be a nonempty name-to-config mapping")
    if set(missions) - set(TASKS):
        raise ValueError("Use canonical benchmark mission names")
    requested = args.missions or list(missions)
    excluded = args.exclude or []
    if len(set(requested)) != len(requested) or (set(requested) | set(excluded)) - set(missions):
        raise ValueError("Duplicate or unknown mission name")
    selected = [name for name in requested if name not in excluded]
    if not selected:
        raise ValueError("At least one training mission is required")
    if args.transfer and (len(selected) != 1 or args.checkpoint):
        raise ValueError("--transfer needs exactly one --missions target and no --checkpoint")
    steps = args.steps_per_mission if args.steps_per_mission is not None else config["steps_per_mission"]
    envs = args.num_envs if args.num_envs is not None else config["num_envs_per_mission"]
    horizon = args.rollout_steps if args.rollout_steps is not None else config["rollout_steps"]
    for name, value in {**{k: config[k] for k in ("checkpoint_rounds", "keep_checkpoints", "worker_threads", "worker_timeout_s")},
                        "steps_per_mission": steps, "num_envs": envs, "rollout_steps": horizon}.items():
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if steps % (20 * envs):
        raise ValueError("steps_per_mission must be divisible by num_envs * 20 robots")
    if oc4:
        if len(selected) == 1 and not (args.transfer or args.checkpoint or args.resume_latest):
            raise ValueError("Use at least two source missions, or --transfer for one unseen target")
        if len(selected) > 1 and steps % (20 * envs * horizon * schedule.rounds):
            raise ValueError("OC4 budget must cover whole warmup + joint cycles; use --stop-after-rounds to pause")
    scales = config.get("reward_scales", {})
    if set(scales) - set(missions):
        raise ValueError("Unknown mission in reward_scales")
    for value in scales.values():
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("Reward scales must be finite and positive")
    protocol_version = agents_module("network_config").PAPER_PARITY_VERSION
    label = config["name"] + f"_p{protocol_version}"
    if oc4:
        if selector == "ppo":
            label += "_ppo"
        label += f"_s{args.seed}"
        if schedule.fixed_option_steps:
            label += f"_fixed{schedule.fixed_option_steps}"
    if args.transfer or (oc4 and len(selected) == 1):
        label += "_transfer_" + selected[0]
    elif selected != list(missions):
        label += "_on_" + "_".join(selected)
    if args.deadline_mode == "terminal":
        label += "_terminal"
    log_dir = Path(args.log_dir or f"runs/{label}").resolve()
    checkpoint_dir = Path(args.checkpoint_dir or f"checkpoints/{label}").resolve()
    load = agents_module("config_loader").load_config
    specs = []
    for name in selected:
        source = (path.parent / missions[name]).resolve()
        _, variant, cfg, environment = load(source)
        if (variant != "cyclamen" or cfg.trainer_type != "learned_option_critic"
                or cfg.reactive_intra_options != (architecture == "reactive")
                or cfg.linear_intra_options or cfg.adaptive_actor_lr):
            raise ValueError(f"{key} requires {architecture} OC2 configs with non-adaptive actor LR")
        cfg.seed = args.seed + 1009 * list(missions).index(name)
        cfg.total_timesteps = steps
        cfg.horizon = horizon
        cfg.buffer_size_hint = 0
        if oc4 and selector == "ppo":
            cfg.enable_ppo_selector()
        cfg.reward_strength *= scales.get(name, 1.0)
        cfg.log_dir = str(log_dir / name)
        cfg.checkpoint_dir = str(checkpoint_dir / name)
        task = environment.pop("task")
        if task != TASKS[name]:
            raise ValueError(f"Mission {name} must refer to {TASKS[name]}, not {task}")
        environment["num_envs"] = envs
        environment["deadline_mode"] = args.deadline_mode or environment.get("deadline_mode", "interrupted")
        # Include the resolved protocol in the resume fingerprint.
        trainer = asdict(cfg)
        if not cfg.ppo_selector:
            # Keep existing OC3/OC4 resume fingerprints unchanged.
            trainer.pop("ppo_selector")
        specs.append({"name": name, "task": task, "environment": environment, "trainer": trainer})
        if oc4:
            specs[-1]["meta"] = config["meta"]
        # Keep the optional learning block out of reactive v1 specs.
        if "learning" in config or architecture == "recurrent" or any(v is not None for v in cli_learning.values()):
            specs[-1]["learning"] = learning
    # Only task reward scaling, RNG seeds and output paths may differ. This
    # prevents mismatched libraries, optimizers or schedules across workers.
    ignored = {"reward_strength", "seed", "checkpoint_interval", "summary_freq", "log_dir", "checkpoint_dir"}
    comparable = [{k: v for k, v in s["trainer"].items() if k not in ignored} for s in specs]
    if any(c != comparable[0] for c in comparable[1:]):
        raise ValueError("Selected base configs have incompatible network/training settings")
    manifest = {
        "paper_parity_version": protocol_version,
        "specs": [{**s, "trainer": {k: v for k, v in s["trainer"].items() if k not in ("log_dir", "checkpoint_dir")}} for s in specs],
        "seed": args.seed, "steps_per_mission": steps, "num_envs": envs,
        "rollout_steps": horizon, "device": args.device,
    }
    if oc4:
        manifest.update(meta=config["meta"], algorithm="OC4", fast_env=args.fast_env)
    fingerprint = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    return config, specs, manifest, fingerprint, log_dir, checkpoint_dir
