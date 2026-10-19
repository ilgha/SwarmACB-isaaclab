# Full Recurrent OC3 Validation

Implementation and local checks: 2026-10-16 to 2026-10-18.
Configuration: `configs/OC3_recurrent_cyclamen.yaml`.
Python: local `env_isaaclab`; GPU checks used an RTX 5080.

These are execution and numerical checks, not evidence of convergence,
option complementarity, transfer success, or cluster throughput.

## Automated Checks

| Script | Result |
| --- | --- |
| `validate_oc2_training.py` | 12 passed |
| `validate_oc2_architecture.py` | Architecture checks passed |
| `validate_oc3.py` | 10 passed, legacy reactive implementation |
| `validate_oc3_recurrent.py` | 19 passed |
| `validate_oc3_runtime.py` | 9 passed, 1 POSIX-only test skipped on Windows |

The recurrent tests cover single-mission OC2 update equivalence with normalization
disabled and joint clipping, shared/private parameter ownership, two-mission
updates, PopArt prediction preservation and Adam-state rescaling, normalized
termination signals, frozen libraries, resume and playback exports.
The new Slurm file passed `bash -n`; `git diff --check` passed.

## Simulator Checks

All output paths below are relative to this directory.

| Check | Result | Artifacts |
| --- | --- | --- |
| GPU XOR + Foraging stop/resume | Round 1 saved; new process resumed and completed round 2 | `runs`, `checkpoints` |
| All five missions, CPU | 400 decisions/environment, two environments, episode resets, backward passes and final exports completed | `all_runs`, `all_checkpoints` |
| GPU frozen transfer to DirGate | One update completed; exported source library remained bit-for-bit unchanged | `transfer_runs`, `transfer_checkpoints` |
| GPU XOR + Foraging, normal learning schedule | Two rounds, 40,000 robot decisions/mission, 72 shared Adam steps | `update_runs`, `update_checkpoints` |

The all-mission one-round test reached its tiny budget before optimization, so
the existing linear learning-rate schedule was zero for that update. It tests
rollouts, resets, loss/backward computation and exports, not parameter learning.
The separate two-round GPU test used the normal 120M-per-mission budget and
stopped early explicitly. Its final shared and private actor learning rates were
0.00029990000003333333; 31 shared parameters had nonzero Adam first moments.
All shared-library tensors and recorded TensorBoard scalars were finite.

At the end of that GPU test, PopArt had updated twice for each mission. Return
scales were 41.17395 for XOR and 1.0 for Foraging. These scales describe the
sampled return targets, not episode scores. The sparse-target scale floor was
active in Foraging. No conclusion about future performance follows from this.

Measured two-mission GPU times, excluding initial startup: collection 42.11 and
45.03 seconds; update plus IPC 5.89 and 5.33 seconds. These are local smoke-test
timings, not an HPC speed estimate. Four/five simultaneous GPU workers have not
been tested on the cluster with this version.

## Reproduce the Nonzero-Learning-Rate Check

From the repository root, with unused output directories:

```bash
python scripts/train_oc3.py --config configs/OC3_recurrent_cyclamen.yaml --missions XOR Foraging --stop-after-rounds 2 --headless --log_dir runs/OC3_recurrent_update_smoke --checkpoint_dir checkpoints/OC3_recurrent_update_smoke
```

Repeat the same command with `--resume-latest` to run two more completed rounds.
Remove `--stop-after-rounds 2` to continue to the configured budget.

## HPC Pilot

After deploying these changes, from the repository root:

```bash
mkdir -p logs
sbatch --array=0 scripts/hpc/train_oc3_recurrent.slurm DirGate
```

This trains on XOR, Homing, Foraging and Sheltering, leaving Directional Gate
unseen. The budget is 120M robot decisions per mission, 480M in total. Omit
`DirGate` to include all five missions, with a 600M aggregate budget. Start with
one seed and inspect per-mission rewards, gradients, option usage and wall time.

The script resumes its own latest completed-round checkpoint on resubmission.
It does not migrate old reactive OC3 runs or submit continuation jobs. Do not
submit concurrent jobs for the same seed and output directory. The 72-hour
allocation may require resubmission; it is not a guaranteed completion time.
