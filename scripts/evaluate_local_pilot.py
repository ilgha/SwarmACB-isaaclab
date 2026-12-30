"""Paired local experiments using the standard headless, stochastic evaluator."""

import argparse
import csv
import json
import random
import sys
from pathlib import Path


class SwapSchedules:
    """Replay the learned swarm's termination schedules on different robots."""

    def __init__(self, seed):
        self.seed = seed
        self.index = None
        self.pending = {}

    def __call__(self, policy, events):
        key = policy["checkpoint"]
        if self.index is None:
            rng = random.Random(self.seed)
            ids = list(range(events.shape[1]))
            permutations = []
            for _ in range(events.shape[0]):
                perm = rng.sample(ids, len(ids))
                while any(x == y for x, y in enumerate(perm)):
                    perm = rng.sample(ids, len(ids))
                permutations.append(perm)
            self.index = ev.torch.tensor(permutations, device=events.device)
        if policy["method"] == "learned":
            assert key not in self.pending
            self.pending[key] = events
            return events
        assert policy["method"] == "swapped"
        return self.pending.pop(key).gather(1, self.index)


def specs_for(args):
    if args.experiment == "dominant":
        historical = Path("analysis/oc2_checkpoint_review_2026-09-16/dirgate/learned/controller_summary.csv")
        with historical.open(newline="") as stream:
            previous = {int(r["run_index"]): r for r in csv.DictReader(stream)}
    if args.experiment != "homing":
        if args.experiment == "oc1":
            prefix, family, filename = "OC", "v8", "option_critic_final.pt"
        else:
            prefix, family, filename = "OC2", "aoc_v7", "option_critic_2_final.pt"
        for i in range(10):
            folder = Path(f"checkpoints/{prefix}_DirGate_cyclamen_{family}_hpc_{i}")
            if args.experiment == "dominant":
                option = max(range(6), key=lambda k: float(previous[i][f"learned_option_{k}_fraction"]))
                yield dict(method="dominant", termination_label="never", forced_option=option,
                           config="configs/OC2_DirGate_cyclamen.yaml", checkpoint=folder / filename)
                continue
            for mode in ("learned", "swapped"):
                yield dict(method=mode, termination_label=mode, config=f"configs/{prefix}_DirGate_cyclamen.yaml",
                           checkpoint=folder / filename)
    else:
        protocol = json.loads((Path("analysis") / args.pilot / "protocol.json").read_text())
        for seed in protocol["seeds"]:
            for arm in protocol["arms"]:
                folder = Path("checkpoints") / args.pilot / f"{arm}_{seed}"
                yield dict(method=arm, config=protocol["config"],
                           checkpoint=folder / f"poca_{args.step}.pt")


def evaluate(args, specs, output):
    swap = SwapSchedules(args.seed + 4) if args.experiment in ("oc1", "oc2") else None
    env, _, dt, period = ev._load_env(specs[0]["config"], len(specs) * args.scenarios,
                                      learned_options=args.experiment in ("oc2", "dominant"))
    try:
        results = ev._evaluate_checkpoints_parallel(
            env, specs, dt, period, args.seed, args.scenarios, termination_hook=swap,
        )
        if swap is not None:
            assert not swap.pending
        assert len(results) == args.scenarios * len(specs)
        assert len({r["scenario_id"] for r in results}) == args.scenarios
        assert all(r["episode_steps_mean"] == env.unwrapped.max_episode_length for r in results)
        if args.experiment == "dominant":
            assert all(r["fractions"][r["forced_option"]] == 1 and not r["switch_count"]
                       and not r["termination_count"] for r in results)
        if swap is not None:
            learned = {(r["run_index"], r["scenario_id"]): r["termination_count"]
                       for r in results if r["method"] == "learned"}
            assert all(learned[r["run_index"], r["scenario_id"]] == r["termination_count"]
                       for r in results)
        manifest = dict(vars(args), decision_dt=dt, decision_period=period, stochastic=True,
                        permutation=swap.index.tolist() if swap else None,
                        controllers=[s["record"] for s in specs])
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2))
        with (output / "episodes.csv").open("x", newline="") as stream:
            keys = ["mission", "method", "run_index", "episode_index", "evaluation_seed",
                    "scenario_id", "reward_mean", "episode_steps_mean", "switch_count",
                    "switch_rate", "termination_count", "termination_rate", "mean_dwell_seconds",
                    "fractions", "forced_option"]
            writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)
        for arm in sorted({s["method"] for s in specs}):
            scores = [r["reward_mean"] for r in results if r["method"] == arm]
            print(f"[Pilot] {arm}: mean reward {sum(scores) / len(scores):.4f}, episodes {len(scores)}")
        print(f"[Pilot] Saved to {output}", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["homing", "oc1", "oc2", "dominant"])
    parser.add_argument("--scenarios", type=int, required=True)
    parser.add_argument("--seed", type=int, default=815117)
    parser.add_argument("--pilot", help="Homing experiment name from local_homing_pilot.py")
    parser.add_argument("--step", type=int, default=24000)
    args = parser.parse_args()
    if args.scenarios < 1 or args.seed < 0 or (args.experiment == "homing" and not args.pilot):
        parser.error("Provide positive scenarios, nonnegative seed and a pilot for Homing")
    specs = list(specs_for(args))
    for spec in specs:
        if not spec["checkpoint"].is_file():
            raise FileNotFoundError(spec["checkpoint"])
    if args.experiment != "homing":
        output = Path("analysis") / f"dirgate_{args.experiment}_swap_{args.seed}"
        sys.argv[1:] = ["--mission", "dirgate", "--allow-legacy"]
    else:
        output = Path("analysis") / args.pilot / f"evaluation_{args.step}_{args.seed}"
        sys.argv[1:] = ["--mission", "homing", "--allow-partial"]
    output.mkdir(parents=True, exist_ok=False)
    sys.argv.extend(["--seed", str(args.seed)])
    import evaluate_behavior_time as ev

    try:
        evaluate(args, specs, output)
    finally:
        ev.simulation_app.close()
