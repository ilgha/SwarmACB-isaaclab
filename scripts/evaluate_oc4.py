#!/usr/bin/env python3
"""Compare OC4 checkpoints and option interventions on paired Isaac layouts."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean
import sys

from _oc3_config import TASKS


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-dir", required=True, type=Path)
    parser.add_argument("--mission", choices=sorted(TASKS), required=True)
    parser.add_argument("--steps", type=int, nargs="+", help="Archived robot decisions per mission; default: final")
    parser.add_argument("--scenarios", type=int, default=32)
    parser.add_argument("--seed", type=int, default=815117)
    parser.add_argument("--output", type=Path, required=True, help="New directory for scenario CSV and provenance")
    args = parser.parse_args()
    if args.scenarios < 1 or not 0 <= args.seed < 2**32 - 3:
        parser.error("Use positive scenario counts and a nonnegative 32-bit seed")
    if args.steps and (min(args.steps) < 1 or len(args.steps) != len(set(args.steps))):
        parser.error("Use distinct positive archive steps")
    if args.output.exists():
        parser.error(f"{args.output} already exists; choose a fresh directory")
    args.paths = {}
    for step in args.steps or [None]:
        folder = args.checkpoint_dir
        if step is not None:
            folder = folder / "archive" / f"step_{step:09d}"
        path = folder / args.mission / "option_critic_2_final.pt"
        if not path.is_file():
            parser.error(f"No mission export at {path}")
        args.paths[step] = path
    return args


def evaluate(ev, args):
    def keep_initial(policy, terminate):
        if policy["termination_label"] == "initial_only":
            return ev.torch.zeros_like(terminate)
        return terminate

    config = f"configs/OC2_{args.mission}_cyclamen.yaml"
    n = args.scenarios
    _, _, cfg, _ = ev.load_config(config)
    arms = [("manager", -1), ("initial_only", -1)] + [(f"fixed_{i}", i) for i in range(cfg.num_options)]
    env, _, dt, period = ev._load_env(config, n * len(arms), learned_options=True)
    rows, records = [], []
    ids = None
    try:
        for step, path in args.paths.items():
            export = ev.torch.load(path, map_location="cpu", weights_only=True)
            actual = export["global_step"]
            if (not export.get("oc4_stage") or export.get("option_critic_phase") != 4
                    or export.get("oc3_mission") != args.mission or (step is not None and actual != step)):
                raise ValueError(f"{path}: unexpected OC4 export, mission or step")
            specs = [dict(method="OC4", checkpoint=path, config=config, forced_option=option,
                          termination_label=label) for label, option in arms]
            results = ev._evaluate_checkpoints_parallel(env, specs, dt, period, args.seed, n,
                                                         termination_hook=keep_initial)
            if len(results) != n * len(arms):
                raise RuntimeError("Missing episodes in paired evaluation")
            if ids is None:
                ids = [r["scenario_id"] for r in results[:n]]
            if len(set(ids)) != n:
                raise RuntimeError("Duplicate initial layouts")
            records.append({**specs[0]["record"], "stage": export["oc4_stage"],
                            "fixed_option_steps": export["fixed_option_steps"]})
            for index, (label, option) in enumerate(arms):
                group = results[index*n:(index+1)*n]
                if [r["scenario_id"] for r in group] != ids:
                    raise RuntimeError("Layouts differ across arms or checkpoints")
                for i, row in enumerate(group):
                    if row["episode_steps_mean"] != env.unwrapped.max_episode_length:
                        raise RuntimeError("Incomplete episode")
                    if index and (row["switch_count"] or row["termination_count"]):
                        raise RuntimeError("A held option changed during evaluation")
                    if option >= 0 and row["fractions"][option] != 1:
                        raise RuntimeError("Forced option was not executed")
                    scale = row["episode_steps_mean"] if args.mission == "XOR" else 1
                    row.update(step=actual, score=row["reward_mean"] / scale,
                               manager_minus_arm=(results[i]["reward_mean"] - row["reward_mean"]) / scale)
                rows.extend(group)
                print(f"[OC4] {args.mission} step={actual} {label}: "
                      f"score={mean(r['score'] for r in group):.3f} "
                      f"manager-minus-arm={mean(r['manager_minus_arm'] for r in group):+.3f}", flush=True)
    finally:
        env.close()
    args.output.mkdir(parents=True, exist_ok=False)
    keys = ["mission", "step", "scenario_id", "evaluation_seed", "termination_mode", "reward_mean", "score",
            "manager_minus_arm", "episode_steps_mean", "switch_count", "switch_rate", "termination_count",
            "termination_rate", "mean_dwell_seconds", "fractions"]
    with (args.output / "episodes.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    meta = dict(seed=args.seed, scenarios=n, stochastic=True, decision_dt=dt, checkpoints=records)
    (args.output / "protocol.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    args = parse_args()
    # The existing Isaac evaluator launches Kit on import and owns the application.
    sys.argv[1:] = ["--mission", args.mission.lower(), "--allow-partial", "--seed", str(args.seed)]
    import evaluate_behavior_time as ev
    try:
        evaluate(ev, args)
    finally:
        ev.simulation_app.close()
