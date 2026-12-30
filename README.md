# SwarmACB Isaac Lab

Multi-agent swarm robotics reinforcement learning built on
[Isaac Lab](https://isaac-sim.github.io/IsaacLab/).

This repository reimplements the SwarmACB/CASA swarm missions in Isaac Lab. It
uses 20 simulated e-puck robots in a shared dodecagonal arena and trains the
collective behavior with MA-POCA (Multi-Agent POsthumous Credit Assignment).

## Protocol p6

Start new experiments from fresh weights. The previous simulator had invisible
gate walls in XOR and retained wheel commands on reset. New default paths add
`_p6` (before `_hpc_<seed>` on Lyra). Explicit output paths are used verbatim:
choose new ones. Old controllers remain playable but their training states and
OC3 libraries cannot resume or transfer into this protocol. Re-evaluating an
old policy in the corrected environment is not equivalent to retraining it.

The default follows the available Unity implementation: policy every five
10 Hz ticks, bootstrap at benchmark deadlines, and POCA critic dimensions
inherited from the actor unless explicitly configured. These are **not**
claims of exact manuscript replication. For controlled Homing comparisons,
change one factor at a time, keeping seeds, observations and budget fixed:

```bash
python scripts/train.py --config configs/Homing_cyclamen.yaml --headless --seed 0
python scripts/train.py --config configs/Homing_cyclamen.yaml --headless --seed 0 --deadline-mode terminal
python scripts/train.py --config configs/Homing_cyclamen.yaml --headless --seed 0 --critic-profile paper
```

`--deadline-mode terminal` ends the return at the scored deadline; ordinary
rollout boundaries still bootstrap. The default `interrupted` uses pre-reset
state for the bootstrap. Both single-task and OC3 launchers accept this flag.
`--critic-profile paper` is a POCA-only architecture ablation: four attention
heads, width 128, two 128-unit ReLU layers after attention, no critic LSTM.
The actor is unchanged, as are the entity embeddings and attention block.
The corresponding YAML keys are `environment.deadline_mode` and
`critic_settings.profile`. Default paths distinguish the paper and terminal
ablations. A decision period must divide the episode clock exactly.

## Faster Headless Training

Use `--fast-env` with `scripts/train.py`, `scripts/train_oc3.py` or `scripts/train_oc4.py` on CUDA.
It replays the original kinematics, collision, sensor and scoring kernels
between synchronized episode boundaries. IsaacLab still starts, handles
resets and captures pre-reset bootstrap observations. The Kit clock and
scene do not advance on replayed ticks. Only use this for the five headless
kinematic benchmarks, not GUI, cameras, events or PhysX-controlled bodies.
Omit the flag for ordinary IsaacLab stepping.

For classical Cyclamen and fixed-option OC1, `--batched-lstm` also processes
each padded actor training sequence in one call. Sequences stop at resets.
The objectives and masks are unchanged, but floating-point rounding can
change the trajectory of a long run. Leave this flag off for strict
checkpoint comparisons. OC2 and OC3 already train on whole sequences.
The local Homing pilot accepts both flags. Neither flag changes the output
paths, training budget, number of environments or decision period.

```bash
python scripts/train.py --config configs/Homing_cyclamen.yaml --headless --fast-env --batched-lstm --seed 0 --log_dir runs/Homing_fast_p6_0 --checkpoint_dir checkpoints/Homing_fast_p6_0
python scripts/train.py --config configs/OC_Homing_cyclamen.yaml --headless --fast-env --batched-lstm --seed 0 --log_dir runs/OC_Homing_fast_p6_0 --checkpoint_dir checkpoints/OC_Homing_fast_p6_0
```

To compare replay and ordinary stepping with identical inputs and CUDA RNG
state over two short episodes, run one mission per process:

```bash
python scripts/validate_fast_env.py DirGate
python scripts/validate_fast_env.py Foraging --continuous
```

## Implemented Missions

All five benchmark missions are available as Gymnasium tasks:

| Mission | Task ID | Duration | Light | Reward / performance |
|---|---|---:|---|---|
| XOR aggregation | `SwarmACB-XOR-v0` | 180 s | No | Number of robots in the most occupied black target |
| Homing | `SwarmACB-Homing-v0` | 120 s | No | Final number of robots inside the black goal |
| Foraging | `SwarmACB-Foraging-v0` | 180 s | Yes | Food-to-nest trips completed by the swarm |
| Sheltering / SCA | `SwarmACB-Sheltering-v0` | 180 s | Yes | Number of robots inside the central white shelter |
| Directional Gate | `SwarmACB-DirectionalGate-v0` | 120 s | Yes | Correct minus incorrect gate crossings |

Sheltering aliases are also registered:

```text
SwarmACB-SCA-v0
SwarmACB-SHL-v0
```

## Architecture

```text
SwarmACB_isaac/
  configs/
    DirGate_*.yaml              # Directional Gate configs for all CASA variants
    XOR_cyclamen.yaml           # Cyclamen config for XOR
    Homing_cyclamen.yaml        # Cyclamen config for Homing
    Foraging_cyclamen.yaml      # Cyclamen config for Foraging
    Sheltering_cyclamen.yaml    # Cyclamen config for Sheltering/SCA
  scripts/
    train.py                    # Training entry point
    play.py                     # Evaluation / replay from checkpoint
    manual_control.py           # Pygame manual control, no Isaac Sim
    manual_control_isaac.py     # Isaac Sim viewport manual control / fast viewer
    hpc/                        # Cluster helper scripts
  source/SwarmACB_isaac/SwarmACB_isaac/tasks/direct/
    agents/                     # POCA, OC1/OC2 and multimission OC3
    epuck/                      # E-puck sensors and behavior modules
    missions/
      directional_gate/
      xor_aggregation/
      homing/
      foraging/
      sheltering/
```

## CASA Variants

The trainer supports the five CASA variants:

| Variant | Observation | Action | Notes |
|---|---:|---|---|
| `dandelion` | 24 | Continuous wheel velocities | Full sensor vector, direct motor control |
| `daisy` | 24 | Discrete module ID | Full sensors, behavior module selection |
| `lily` | 4 | Discrete module ID | Ground sensors plus neighborhood density |
| `tulip` | 4 | Discrete module ID | Lily observation with a smaller network |
| `cyclamen` | 4 | Discrete module ID | Lily observation with LSTM memory |

The six discrete behavior modules are:

```text
0 Stop, 1 Exploration, 2 Attraction, 3 Repulsion, 4 Phototaxis, 5 Anti-phototaxis
```

## Fixed-Option Option-Critic

Phase 1 of the Option-Critic implementation starts from `cyclamen`, the final
SwarmACB controller form: 4 local observation values, a recurrent memory, and
the six predefined ACB behavior modules.

In this mode, the behavior modules are fixed options. The learner does not learn
new intra-option motor policies yet. It learns:

- a shared recurrent local policy over the six fixed options
- a shared local per-option termination model
- an auxiliary centralized permutation-invariant team-value critic, `V(s)`
- a centralized permutation-invariant collective option critic,
  `Q_Omega(s, omega_vector)`
- a centralized POCA-style counterfactual baseline for each robot

Execution is still decentralized: each robot keeps its current module until the
learned termination model switches it to another module. This isolates the value
of temporal abstraction before adding learned intra-option policies and
attention/diversity in a later phase. The centralized critics are used only
during training and are not part of the deployed robot controller.

The implementation keeps the SwarmACB counterfactual philosophy: when evaluating
robot `i`, all peers keep their active modules fixed. The selector PPO advantage
uses the learned POCA-style approximation:

```text
A_i(s, omega_vector) = G_t - b_i(s, omega_-i)
```

**OC1 training schema 8** uses option-conditioned lambda returns, like corrected
OC2. The next joint option vector is sampled from each robot's independent
continue/reselect decision:

```text
T_i(k | h_i,t+1, omega_i) = (1 - beta_i,omega_i) * 1[k = omega_i]
                          + beta_i,omega_i * pi_O(k | h_i,t+1)
omega'_i ~ T_i
G_t = r_t + gamma * [(1 - lambda) * Q_Omega(s_t+1, omega') + lambda * G_(t+1)]
```

The actual next choice is used within a rollout. Cutoffs use a virtual sample
without advancing live recurrent memory; further collection replaces it with
the actual next choice. Time limits bootstrap from captured pre-reset local
observations and critic state, while true terminals do not bootstrap. The
state-only `V(s)` remains an auxiliary value head, not the return bootstrap.

For termination, the critic evaluates robot `i`'s six alternatives at `s_t+1`
while holding its peers' **next sampled options** `omega'_-i` fixed. The focal
selector probabilities are stored from collection, not recomputed after PPO
updates. This is a sampled swarm extension of the arrival-state advantage:

```text
V_i(s_t+1, omega'_-i) = sum_k pi_O(k | h_i,t+1) *
  Q_Omega(s_t+1, (omega'_-i, k))

A_i^term = Q_Omega(s_t+1, (omega'_-i, omega_i)) - V_i(s_t+1, omega'_-i)
```

The termination loss uses `A_i^term + xi`, where `xi` is configured as
`termination_penalty`. A small positive value encourages temporally extended
options. The advantage is detached, and terminal transitions are masked out.
The replacement calculation enumerates only six focal alternatives, not the
collective joint-option space. Option selection remains a recurrent PPO policy
trained at option boundaries.

The six behavior modules, networks, PPO selector, regularization, and all five
mission configurations are unchanged. Manager architecture version 7 remains
playable; training schema 8 identifies the corrected targets. Older training
checkpoints are rejected for resume, but their managers remain usable in play
and evaluation scripts. Run from fresh weights in new output directories:

```bash
python scripts/train.py --config configs/OC_DirGate_cyclamen.yaml --headless --log_dir runs/OC_DirGate_cyclamen_v8_p6_local --checkpoint_dir checkpoints/OC_DirGate_cyclamen_v8_p6_local
```

The five `scripts/hpc/train_oc_<mission>.slurm` launchers now write to
`OC_<mission>_cyclamen_v8_p6_hpc_<seed>` to preserve the earlier OC1 results.
These version numbers are specific to each trainer: corrected OC1 uses schema
8, and corrected OC2 uses schema 7. Compare fresh seeds for both methods;
corrected training signals do not guarantee a higher score or diverse options.

## Learned Option-Critic Phase 2

Phase 2 is configured as `trainer_type: learned_option_critic` and uses the
working name `OC2_cyclamen`. Phase 1 treats each behavior module as one fixed
option. Phase 2 removes those predefined modules from the action path and
learns every option end to end from sensors to the two wheel commands.
`network_settings.num_options` controls the number of learned options; the
original OC2 benchmark learns six. `OC2-2` is the controlled two-option
ablation: it changes only `num_options` while preserving the architecture,
optimizer, exploration schedule, mission budget, and counterfactual losses.
The `cyclamen` name denotes the recurrent, decentralized actor and collective
counterfactual lineage, not reuse of Cyclamen's behavior modules.

OC2 architecture version 4 is derived from Attention Option-Critic (AOC). For robot
`i` and option `omega`:

```text
h_i,omega = attention_omega(x_i, manager_memory_i)
x_i,omega = h_i,omega * x_i

local option value Q_i^Omega(x_i,omega),
intra-option wheel policy pi_i,omega(a_i | x_i,omega), and
termination beta_i,omega(x_i)
    all consume only the encoded x_i,omega and its option memory
```

Here `x_i` is the full 24-value local sensor vector used by the direct motor
controller. Every option has separate recurrent state and its own value,
two-wheel policy, termination, and attention output heads, while all robots
share the same parameters. There is no unmasked shortcut to an option value,
wheel policy, or termination head.

As in the original AOC implementation, there is no separately learned PPO
selector. New options are selected epsilon-soft from the attended option
scores. As in AOC, exploration is annealed early: epsilon decreases linearly
from `1.0` to `0.1` during the first 10% of training and stays at `0.1`
afterward. The local `Q_i^Omega` head is regressed to the team lambda return so it
is a genuine option-value estimate and can define the epsilon-soft manager.
Counterfactual baselines are used for policy credit, not as value targets.

Training remains centralized and execution decentralized. One local value and
three centralized critic roles separate the objectives:

```text
Q_i^Omega(x_i, omega_i)              local attended option value (execution)
V(s)                                auxiliary team value (not a bootstrap)
b_i^U((s, omega), a_-i)              wheel-action counterfactual baseline
Q_Omega(s, omega_vector),
b_i^Omega(s, omega_-i)               collective option value and baseline
```

The intra-option PPO advantage omits only robot `i`'s wheel action; its active
option and every peer option/action remain fixed:

```text
A_i^U       = lambda_return - b_i^U((s, omega), a_-i)
Q_i target  = lambda_return
```

Schema-7 training uses **option-conditioned lambda returns**. Given the current
joint option vector `omega`, each robot independently continues or reselects at
the next observation. Its arrival distribution is:

```text
T_i(k | x_i', omega_i) = (1 - beta_i,omega_i(x_i')) * 1[k = omega_i]
                        + beta_i,omega_i(x_i') * pi_i^Omega(k | x_i')

omega'_i ~ T_i
G_t = r_t + gamma * [(1 - lambda) * Q_Omega(s', omega') + lambda * G_(t+1)]
```

Inside a rollout, `omega'` is the actual next joint choice. At its cutoff, a
virtual arrival choice bootstraps the return without advancing the actor or
critic memory. If collection continues before optimization, the actual next
choice replaces that virtual sample. A time limit bootstraps from captured
**pre-reset** sensors and critic state; a true terminal transition does not
bootstrap. This retains the existing time-limit-as-interruption convention.

The old option-blind `V(s')` bootstrap could blend the values of options that
have different futures despite identical current observations. It no longer
defines the return target. `V(s)` remains an auxiliary regression/diagnostic
head, so the actor and critic architectures are unchanged.

Termination compares the focal robot's alternatives while holding its peers'
**next** sampled options fixed, not their options before arrival. The stored
behavior selector supplies the focal probabilities, and the centralized critic
supplies the candidate values:

```text
V_i^Omega(s', omega'_-i) = sum_k pi_i^Omega(k | x_i') *
  Q_Omega(s', (omega'_-i, k))

L_beta = beta_i,omega(s') *
  [Q_Omega(s', (omega'_-i, omega_i)) - V_i^Omega(s', omega'_-i)]
```

Only the focal robot's alternatives are enumerated. Sampling the peers gives
an estimate of their arrival expectation without enumerating `K^N` joint
choices. The advantage is detached for the beta gradient, and terminal/reset
transitions are excluded from this loss.

This is an **AOC-derived swarm method, not a verbatim AOC reproduction**:
[AOC equations (3)-(6)](https://arxiv.org/html/2201.02628v1) motivate the arrival
value and termination advantage. Here the extension uses a centralized
joint-option critic, counterfactual wheel credit, recurrent local sensors,
continuous actions, and sampled on-policy lambda returns. AOC's Algorithm 1
instead uses a greedy-max off-policy bootstrap; these are distinct choices.

There is one termination function per learned option. Beta starts at `0.27`,
matching Phase 1's `sigmoid(-1)` initialization; this avoids the weak gradient
caused by the former `0.05` initialization while leaving persistence to be
learned. AOC does not add a deliberation cost to this gradient; its temporal
persistence comes from the L1 difference penalty between consecutive attention
masks. OC2 therefore uses `termination_penalty: 0.0`, no beta prior, no
option-usage balance loss, and no direct option-entropy objective. Pairwise
cosine attention similarity and the temporal L1 loss are the two AOC
regularizers. Their `2:1` weight ratio follows the paper; the absolute scale is
reduced for the normalized batched losses used here.

Each option learns a diagonal Gaussian over raw left/right wheel actions, with
its own learned state-independent standard deviations. The sampled raw action
is used for PPO and the counterfactual critic; the actuator receives
`clip(action, -3, 3) / 3`, matching the continuous ML-Agents policy used by the
Unity-parity controller. PPO ratios use the same per-wheel convention as that
baseline and are evaluated against one immutable recurrent actor snapshot per
update. The original AOC experiments use discrete primitive actions, so this
Gaussian is the necessary continuous-control adaptation; option selection,
attention conditioning, and termination retain the AOC construction.

The local option value is value-regressed, option choice is epsilon-soft, and
termination uses the arrival-state gradient above. Actor and critics both
start at the Cyclamen learning rate `3e-4`; automatic KL learning-rate
adaptation is off. The actor, option paths, and centralized critics use the
`128 x 1` Cyclamen capacity. Fused Adam and TF32 are used when supported,
without changing the learning objective.

For Phase 2 validation, monitor `Policy/Option Usage/*`,
`Policy/Intra-Option Std/*`, `Policy/Mean Absolute Wheel Action`,
`Policy/Wheel Action Clipping`, `Policy/Mean Termination Probability`,
`Policy/Termination Probability/*`, `Policy/Switch Rate`,
`Policy/Option Switch Rate/*`, `Policy/Mean Option Duration Decisions`,
`Policy/Local Option Value Spread`, wheel entropy, and both attention losses.
`Diagnostics/Initial Policy KL` must be approximately zero. Comparable task
reward alone is not sufficient evidence that distinct temporal options formed.

Version-4 actors are unchanged; **schema-7 training checkpoints** identify the
corrected return and termination context. Older training checkpoints, including
schema 6, cannot resume this objective. Their actors remain playable for
comparison. Start a fresh six-option run, without `--checkpoint`:

```bash
python scripts/train.py --config configs/OC2_Foraging_cyclamen.yaml --headless --log_dir runs/OC2_Foraging_cyclamen_aoc_v7_p6_local --checkpoint_dir checkpoints/OC2_Foraging_cyclamen_aoc_v7_p6_local
```

Use a new output directory for each repeat. All OC2/OC2-2 mission configs retain
their previous capacities, hyperparameters, reward, sensors, and wheel mapping;
Classical Cyclamen is unchanged; OC1 receives the matching schema-8 corrections
described above. These corrections remove specific
inconsistencies, but do not guarantee diverse
options. Compare multiple fresh seeds on both reward and the existing forced
option/termination ablations before drawing that conclusion.

## OC2-mini: Reactive Learned Options

`OC2-mini_cyclamen` is a separate capacity-reduction experiment, not a
replacement for OC2. It still learns **six continuous two-wheel options**;
it never selects the predefined Cyclamen behavior modules.

Set `network_settings.reactive_intra_options: true` to select this architecture:

- **Attention:** current 24-channel local sensors -> feedforward attention
  encoder -> six sigmoid masks. No recurrent state enters these masks.
- **Motor policies:** masked sensors -> shared 128-unit Swish layer -> one
  two-wheel Gaussian mean head per option, plus learned per-option log standard
  deviations. There is no LSTM or recurrent fusion layer in the motor path.
- **Option values and termination:** the same masked sensor encoding ->
  per-option LSTM state -> feedforward fusion -> separate Q and beta heads.
  Epsilon-soft Q selection and call-and-return execution are unchanged.
  All option memories update on each decision, as in full OC2.

The global manager LSTM is absent in mini. `option_memory_size: 128` still means
64 hidden + 64 cell values per option, **used only by Q and termination**, not
by the wheel policies. `memory_size: 128` retains the centralized critics'
memory size and the attention encoder width (64). Thus identical current
observations always give identical wheel distributions for a fixed option,
regardless of history; history can still affect which option runs and when it
terminates. Temporal attention regularization is a training loss, not runtime
memory. The original full OC2 architecture and old playback remain supported.

The five `configs/OC2-mini_<Mission>_cyclamen.yaml` files keep OC2's width,
optimizer, counterfactual critics, attention losses, control cadence, rewards,
and mission-specific training budgets. Removing recurrence also removes the
motor path's recurrent fusion layer; this is **not** a parameter-count-matched
recurrence-only ablation. We do not additionally shrink the width or tune the
learning settings at the same time.

Start a fresh local run, for example:

```bash
python scripts/train.py --config configs/OC2-mini_Foraging_cyclamen.yaml --headless
```

Mission names are `DirGate`, `XOR`, `Homing`, `Foraging`, and `Sheltering`.
Use separate `--log_dir` and `--checkpoint_dir` for additional repeats. Resume
with the same mini config and `--checkpoint <path>/option_critic_2_final.pt`.
Mini uses **actor architecture 5, training schema 7**; full OC2 uses architecture
4, schema 7. Cross-architecture training resumes are rejected. Do not resume
a full OC2 checkpoint into a mini experiment.

Submit ten independent mini designs per mission from the project root on HPC:

```bash
mkdir -p logs
sbatch scripts/hpc/train_oc2_mini_dirgate.slurm
sbatch scripts/hpc/train_oc2_mini_xor.slurm
sbatch scripts/hpc/train_oc2_mini_homing.slurm
sbatch scripts/hpc/train_oc2_mini_foraging.slurm
sbatch scripts/hpc/train_oc2_mini_sheltering.slurm
```

These launchers use distinct `OC2-mini_<Mission>_cyclamen_v1_p6_hpc_<seed>` run and
checkpoint directories, and the existing common launcher without extra retries.

Playback automatically reconstructs mini from its checkpoint:

```bash
python scripts/play.py --config configs/OC2-mini_Foraging_cyclamen.yaml --checkpoint checkpoints/OC2-mini_Foraging_cyclamen_p6/option_critic_2_final.pt
```

The existing evaluator also loads mini through the OC2 interface. Keep its
outputs separate from full OC2:

```bash
python scripts/evaluate_behavior_time.py --mission foraging --methods oc2 --oc2-config configs/OC2-mini_Foraging_cyclamen.yaml --oc2-pattern "OC2-mini_Foraging_cyclamen_v1_p6_hpc_{index}/option_critic_2_final.pt" --num-runs 10 --episodes-per-checkpoint 20 --output-dir analysis/oc2_mini_foraging
```

Run `python scripts/validate_oc2_mini.py` for memory-independence, gradient-path,
checkpoint, config, and counterfactual trainer regression tests. This variant
tests whether reduced motor capacity encourages useful composition; it does
**not** guarantee diverse options or equal usage. Compare mission reward,
actual option changes/dwell times, and forced-single-option/termination
ablations across seeds before concluding that the hierarchy is useful.

## OC2-nano: No Motor Hidden Layer

`OC2-nano_cyclamen` is the next capacity ablation of mini. It learns six
continuous wheel policies, not predefined behavior modules. For each option:

```text
current 24D sensors x learned attention mask -> Linear(24, 2) -> wheel means
```

There is **no hidden layer, activation, or recurrent state in the motor head**.
Each option has 48 motor weights, two biases, and two learned log standard
deviations: 312 motor distribution parameters across six options. The Gaussian
sampling and `clip(-3, 3) / 3` wheel action transform are unchanged.

Attention remains mini's memoryless learned network. Thus nano is affine in
the **attended sensors**, not globally linear in the raw sensors. Q and beta
retain mini's 128-unit sensor encoder, per-option memory, and recurrent fusion;
the centralized counterfactual critics are unchanged. Motor gradients bypass
the Q/beta sensor encoder, but motor and high-level losses still share the
attention network. The whole local actor still has 90,388 parameters, including
attention, Q and beta; 312 is only the motor distribution parameter count.
This tests both removing a motor hidden layer and removing
that encoder sharing; it is not a parameter-count-matched ablation.

The five `configs/OC2-nano_<Mission>_cyclamen.yaml` files copy mini's settings
and add `network_settings.linear_intra_options: true` (which requires
`reactive_intra_options: true`). Do **not** set `option_num_layers: 0`: that
setting also configures the Q/beta encoders and is not the nano motor switch.
Optimizer settings, attention losses, six options, mission durations, training
budgets, and decision cadence are kept fixed for comparison.

Start a fresh local training run:

```bash
python scripts/train.py --config configs/OC2-nano_Foraging_cyclamen.yaml --headless
```

Use `DirGate`, `XOR`, `Homing`, `Foraging`, or `Sheltering` in the config name.
Nano uses **actor architecture 6, training schema 7**. Resume only a nano
checkpoint with its matching config using `--checkpoint <path>`; mini/full OC2
checkpoints are not compatible for training resume. Existing playback remains
supported for those older architectures.

Submit ten independent nano designs per mission on HPC:

```bash
mkdir -p logs
sbatch scripts/hpc/train_oc2_nano_dirgate.slurm
sbatch scripts/hpc/train_oc2_nano_xor.slurm
sbatch scripts/hpc/train_oc2_nano_homing.slurm
sbatch scripts/hpc/train_oc2_nano_foraging.slurm
sbatch scripts/hpc/train_oc2_nano_sheltering.slurm
```

Run/checkpoint directories are `OC2-nano_<Mission>_cyclamen_v1_p6_hpc_<seed>`;
these launchers use the unchanged shared HPC launcher. Playback and evaluation:

```bash
python scripts/play.py --config configs/OC2-nano_Foraging_cyclamen.yaml --checkpoint checkpoints/OC2-nano_Foraging_cyclamen_p6/option_critic_2_final.pt
python scripts/evaluate_behavior_time.py --mission foraging --methods oc2 --oc2-config configs/OC2-nano_Foraging_cyclamen.yaml --oc2-pattern "OC2-nano_Foraging_cyclamen_v1_p6_hpc_{index}/option_critic_2_final.pt" --num-runs 10 --episodes-per-checkpoint 20 --output-dir analysis/oc2_nano_foraging
```

Run `python scripts/validate_oc2_nano.py` for affine-map, gradient isolation,
memory independence, config, checkpoint/resume, and counterfactual update tests.
Lower motor capacity is an experiment, not a guarantee of useful diversity.
Compare reward and option/termination interventions across seeds against mini.

## OC4: Reusable Recurrent Options

OC4 tests whether a library trained with **repeatedly replaced managers**
transfers better than OC3's library trained with persistent managers. It is
inspired by the warmup/joint schedule in Frans et al., *Meta Learning Shared
Hierarchies*, not an exact reproduction or a MAML gradient through adaptation.
We keep parallel missions, decentralized robots, counterfactual swarm credit,
and (by default) learned call-and-return terminations.

- Shared across missions: six attention-masked recurrent wheel policies,
  including the recurrent mask path and action standard deviations. They see
  local sensors, not a mission ID, manager hidden state, or privileged critic input.
- Private per mission: a recurrent manager, option selection heads, six
  termination heads, and training critics. The manager reads its own local
  context and detached option features. Manager losses cannot directly alter
  the wheels. The library learns from the intra-option wheel objective, action
  entropy and attention regularizers, with equal weighting across missions.
- At each cycle start we initialize fresh private weights, optimizers, PopArt
  statistics, exploration and episode histories. The library and its central
  Adam state persist. During warmup only the private components train. During
  joint training both groups learn. No constraint forces all six options into use.

### OC4-PPO: option selection

The original OC4 uses epsilon-soft selection from learned local option values.
Pass `--option-selector ppo` for a categorical PPO manager instead. This works
both for training the shared library and for learning a fresh manager on a
frozen library. It does not change wheel policies or the termination objective.

- PPO uses the stored probability of the chosen option and the collective
  return minus the focal robot's counterfactual option baseline. Advantages
  are normalized over actual selections in each mission rollout. Initial
  choices and reselecting the same option count; holds and padding do not.
- The selector uses the PPO clip and entropy schedules, not epsilon-greedy
  exploration. Its logits are not PopArt values. The joint option critic still
  supplies termination credit. The actor KL guard checks both wheels and selector.
- Compare `Environment/Cumulative Reward`, `OC4/option_approx_kl`,
  `OC4/option_entropy`, `OC4/selection_events` and `OC4/actual_option_change_rate`.
  A selection need not change the active option.

For the paired Lyra experiment, **reuse the original ten source libraries**.
This trains only the private components for 180M decisions per seed:

```bash
sbatch --job-name=oc4_ppo_toForaging scripts/hpc/transfer_oc4_foraging.slurm ppo
```

The array reads the original `OC4_cyclamen_without_Foraging_p6_hpc_<seed>`
archive at 120M and writes `OC4_PPO_cyclamen_to_Foraging_p6_hpc_<seed>`.
Omitting `ppo` selects the original baseline. To test PPO **during source
training** separately, use `sbatch scripts/hpc/train_oc4.slurm Foraging ppo`.
For local runs, add `--option-selector ppo` to the examples below, including
on resume. Default paths include `_ppo`; choose distinct explicit paths.
Manager checkpoints are not interchangeable, but the library format is unchanged.

### DirGate + XOR pilot

Run from the repository root in the Isaac Lab environment:

```bash
python scripts/train_oc4.py --missions DirGate XOR --fast-env --seed 0 --dry-run
python scripts/train_oc4.py --missions DirGate XOR --fast-env --seed 0
tensorboard --logdir runs/OC4_cyclamen_p6_s0_on_DirGate_XOR
```

[OC4 configuration](configs/OC4_cyclamen.yaml) defaults to 2 environments x
20 robots x 500 policy decisions = 20,000 robot decisions per mission per
round. **Six cycles of 200 warmup + 800 joint rounds** give 120M decisions
per mission (24M warmup, 96M joint), 240M total in the pilot. These are
experimental settings. Set `--warmup-rounds`, `--joint-rounds` and
`--steps-per-mission` together for other whole-cycle budgets. For a clock-based
ablation, add `--fixed-option-steps 10` (reselect every 5 simulated seconds,
possibly the same option). This removes the learned termination heads.

Use `--stop-after-rounds N` to pause, then repeat the same command without
the stop flag and add `--resume-latest`. Resume restores weights, optimizers,
random states and counters from `oc4_latest.pt`, but starts new simulator episodes.
Do not use OC3 bundles or inference exports for resume. The per-mission
TensorBoard axes count robot decisions; the shared axis sums over missions.
Look at `Environment/Cumulative Reward`, `OC4/cycle`, `OC4/library_frozen`,
`OC4/effective_executed_options` and `OC4/actual_option_change_rate`.
Compare the same phase across cycles: immediate post-reset dips are expected.

### Paired diagnostics

The campaign archives the library and mission policies every 100 rounds
(2M decisions per mission), at phase boundaries and at completion. These
survive rolling checkpoint cleanup. Compare snapshots on identical layouts
with the manager, each robot holding its initially chosen option, and all
robots forced to each of the six options separately:

```bash
python scripts/evaluate_oc4.py --checkpoint-dir checkpoints/OC4_cyclamen_p6_s0_on_DirGate_XOR --mission XOR --steps 64000000 120000000 --scenarios 32 --output analysis/oc4_xor_s0
```

Omit `--steps` for the final export. The output directory must be new.
`episodes.csv` includes the paired manager-minus-control score for each
scenario. Score is raw group return, except for XOR where it is divided by
the number of simulation ticks. `protocol.json` records hashes and settings.
These controls test whether selection and switching help at a checkpoint.
They do not by themselves establish why a training curve declined.

### Held-out transfer

To test the actual four-to-one hypothesis, train a **new library excluding**
the target. A two-source pilot is not a full fold. For example:

```bash
python scripts/train_oc4.py --exclude Homing --fast-env --seed 0 --log_dir runs/OC4_noHoming_p6_s0 --checkpoint_dir checkpoints/OC4_noHoming_p6_s0
python scripts/train_oc4.py --missions Homing --transfer checkpoints/OC4_noHoming_p6_s0/option_library.pt --fast-env --seed 0 --log_dir runs/OC4_toHoming_p6_s0 --checkpoint_dir checkpoints/OC4_toHoming_p6_s0
python scripts/play.py --config configs/OC2_Homing_cyclamen.yaml --checkpoint checkpoints/OC4_toHoming_p6_s0/Homing/option_critic_2_final.pt
```

Transfer rejects a mission listed in the library's source set. The shared
weights stay frozen for the entire target budget. Only a **single fresh**
manager, its terminations and training critics learn, without cycle resets.
Resume transfer using the target command with `--resume-latest` in place of
`--transfer PATH`. Use a separate output directory per source set and seed.
Repeat for each held-out mission. Choose the source budget or snapshot
**without looking at the target**. Compare target learning curves at matched
budgets with frozen OC3 and random-library controls across training seeds.
Run `python scripts/validate_oc4.py` for the CPU regression checks.

## OC3 v2: Full Recurrent Options

Use **`configs/OC3_recurrent_cyclamen.yaml`** for the full-OC2 multimission
experiment. The older reactive OC3 v1 remains available below; the default CLI
config is deliberately unchanged, so always specify the new config explicitly.
This is a fresh campaign, not a continuation of reactive OC3 checkpoints.

### Architecture and Learning

- The entire full-OC2 sensor-to-wheel path is one shared library: recurrent
  attention context, attention masks, sensor encoder, option LSTM, motor feature
  encoder, six wheel heads, and six pairs of action standard deviations.
  The original OC2 widths, recurrent sizes and within-option sharing are retained.
- Each mission owns its six local option-value heads, six termination heads,
  and centralized counterfactual critics. No mission ID, reward or global state
  enters the wheel-policy inputs. Shared weights do not mean shared memory:
  every robot/environment has its own recurrent state, reset at episode boundaries.
  As in full OC2, inactive option memories also process the local observations.
- Per-mission **PopArt** uses one common return mean/scale for all local option
  values and centralized value/baseline heads. Targets and value clipping are in
  normalized units during optimization; public predictions, bootstrapping,
  option selection and reported rewards remain in raw units. Updating statistics
  compensates affine value-head parameters to preserve raw predictions, and
  rescales their Adam moments. The statistics are fixed throughout each update.
- The arrival-state counterfactual termination advantage and termination cost
  are divided by the same positive mission scale, never centered. The direction
  of the termination signal is preserved. Wheel advantages retain OC2's existing
  within-mission normalization. `popart_min_scale: 1.0` prevents amplification
  of nearly constant/sparse targets; `popart_beta: 0.01` updates once per rollout.
- Each round uses equal fresh decision samples and equal mission weights.
  Shared and private actor gradient groups are clipped independently, so a
  private head cannot determine the library's clipping factor. One coordinator
  Adam optimizer updates the averaged library gradient. There is no PCGrad,
  extra diversity reward, forced option balancing, or new termination warmup.
  AOC attention losses, counterfactual credit and KL stopping remain in place.

The configured budget is **120M robot decisions per mission**: 600M for all five
missions, or 480M for a four-mission transfer fold. Two environments per mission
and 500 decisions/environment/round still give 20,000 robot decisions per mission
per round. Multiple Isaac workers can be expensive; a short execution test does
not establish learning quality or a speedup. Profile before starting the array.

### Launch and Resume

```bash
# Resolve all five missions and the full recurrent architecture without Isaac.
python scripts/train_oc3.py --config configs/OC3_recurrent_cyclamen.yaml --dry-run

# Two-mission execution test; same library version and equal samples per mission.
python scripts/train_oc3.py --config configs/OC3_recurrent_cyclamen.yaml --missions XOR Foraging --steps-per-mission 8000 --rollout-steps 100 --headless --log_dir runs/OC3_recurrent_smoke_p6 --checkpoint_dir checkpoints/OC3_recurrent_smoke_p6

# Leave Directional Gate unseen for later frozen-library transfer.
python scripts/train_oc3.py --config configs/OC3_recurrent_cyclamen.yaml --exclude DirGate --headless --log_dir runs/OC3_recurrent_without_DirGate_p6 --checkpoint_dir checkpoints/OC3_recurrent_without_DirGate_p6

# HPC pilot (one seed), then the ten-seed array. mkdir is needed before sbatch.
mkdir -p logs
sbatch --array=0 scripts/hpc/train_oc3_recurrent.slurm DirGate
# After checking the pilot, launch the remaining seeds:
sbatch --array=1-9 scripts/hpc/train_oc3_recurrent.slurm DirGate
# Omit DirGate to train on all five missions (not an unseen-transfer experiment).
```

The new Slurm script uses the fixed HPC folder for its shared launcher, distinct
`OC3_cyclamen_v2_recurrent[_without_<mission>]_p6_hpc_<seed>` directories, and
`--resume-latest`. Resubmitting an unfinished seed restores its latest completed
round. **Do not run two jobs for the same seed/output directory concurrently.**
It does not submit continuation jobs automatically. A 72-hour Slurm allocation
is a wall-time limit, not a guarantee of reaching the configured decision budget.
Completed campaigns with `oc3_final.pt`, the library and all mission exports exit
without retraining. Missing final exports are regenerated on resume.

For local resume, repeat the exact command with `--resume-latest`. Budgets,
mission selection, architecture, device, seed and normalization settings must
match. Simulator episodes restart; weights, optimizers, PopArt statistics,
RNG states and counters are restored. `--stop-after-rounds N` provides a clean
checkpoint boundary for profiling without marking an unfinished run complete.

### Ablations and Transfer

For the single-mission equivalence baseline, select `--missions XOR` (or another
mission) and add `--value-normalization none --gradient-clipping joint` in new
output directories. This disables the multi-task normalization/clipping changes.
Use `--value-normalization popart --gradient-clipping joint` to isolate the
normalization effect. Compare multiple seeds and equal per-mission budgets before
claiming a multi-task benefit; also report total experience across all missions.

```bash
# Freeze every recurrent motor/attention parameter; train only the new task heads/critics.
python scripts/train_oc3.py --config configs/OC3_recurrent_cyclamen.yaml --missions DirGate --transfer checkpoints/OC3_recurrent_without_DirGate_p6/option_library.pt --headless --log_dir runs/OC3_recurrent_transfer_DirGate_p6 --checkpoint_dir checkpoints/OC3_recurrent_transfer_DirGate_p6

python scripts/validate_oc3_recurrent.py
tensorboard --logdir runs
```

Transfer rejects a source-seen mission or a reactive/recurrent architecture
mismatch. Final mission exports use the existing `play.py` with the matching
**`configs/OC2_<mission>_cyclamen.yaml`**, not the mini config. PopArt is folded
into ordinary affine value heads for playback. Resume training only from the
OC3 bundle, not those inference exports.

In addition to raw rewards and actual option changes, each mission logs return
normalization statistics, option sample/selection counts, shared/private gradient
norms, per-objective shared gradients, and collection/update timing. Every ten
rounds, the first minibatch also logs shared-gradient cosines between missions in
the `shared` directory. Cosines are measured before the averaged update; zero
gradients have no cosine. Positive alignment is not evidence of useful skills,
and negative alignment alone does not prove destructive interference. Assess
per-mission reward, option-removal interventions and held-out transfer together.

The launcher retains process-isolated learners and synchronous minibatch IPC.
`Timing/Update And IPC Seconds` makes its cost visible; a centralized GPU learner
is not silently substituted in this version. Reference: [multi-task PopArt](https://arxiv.org/abs/1809.04474).

## OC3 v1: Reactive Options

OC3 learns **one library of six reactive motor policies** across the selected
missions. It starts from OC2-mini: shared reactive attention, a one-hidden-layer
128-unit motor encoder, six wheel heads and six learned pairs of action standard
deviations. Each mission has its own recurrent option values, six terminations,
and centralized counterfactual critics. All robots share network weights but keep
independent options and memories. Mission identity selects the task-specific
networks; it is not an input to the shared sensor-to-wheel mapping.

`scripts/train_oc3.py` coordinates isolated headless Isaac workers, one per
mission, on the requested device. It reuses OC2's arrival-state termination
objective, counterfactual action credit, epsilon-soft option selection and
recurrent rollout handling. This is an AOC-derived swarm experiment, not a
guarantee of diversity or a literal reproduction of single-agent AOC.

### Training Semantics

- Every round collects equal numbers of fresh robot decisions per mission from
  one synchronized policy version. Mission buffers, rewards and histories never
  mix. Episode durations, dynamics, sensors and decision frequency are unchanged.
- Action advantages are normalized within each mission. Critic targets and the
  termination signal retain their task reward units. Optional `reward_scales`
  are explicit positive multipliers; unscaled episode returns are still logged.
- Each paired minibatch averages equally weighted, per-task clipped motor
  gradients into **one shared Adam optimizer**. Private optimizers never own
  shared parameters. Each mission updates its private networks and critics.
- Episode boundaries produce different numbers of padded sequences. Each epoch
  uses the minimum available minibatch count across missions, with independent
  reshuffling. Extra chunks are not reused to give one task more updates.
- If any mission exceeds the policy KL threshold, all actor updates stop for
  that round, including the shared library; task critics continue. There is no
  added usage-balancing objective, forced option assignment or replay buffer.

The default `configs/OC3_cyclamen.yaml` uses one environment per mission and
120 million robot decisions **per mission**: 600 million in an all-five campaign
or 480 million when one is excluded. This is equal decision exposure, not equal
episode counts. One Isaac process per mission consumes more memory than OC2;
profile a pilot before launching the full array. Five GPU workers approach the
16 GB VRAM limit on the local RTX 5080; the cluster's 48 GB cards have more room.
`--device cpu` keeps the networks and environment tensors on CPU for a
lower-VRAM local check (Isaac may still initialize its graphics backend).

```bash
# Inspect resolved missions and budget without starting Isaac.
python scripts/train_oc3.py --dry-run

# All five missions, for characterizing the seen-task repertoire.
python scripts/train_oc3.py --headless

# Transfer fold: learn the library without Directional Gate.
python scripts/train_oc3.py --exclude DirGate --headless --log_dir runs/OC3_without_DirGate_p6 --checkpoint_dir checkpoints/OC3_without_DirGate_p6

# Short two-mission execution check, not a learning-performance experiment.
python scripts/train_oc3.py --missions DirGate Foraging --steps-per-mission 8000 --rollout-steps 200 --headless --log_dir runs/OC3_smoke_p6 --checkpoint_dir checkpoints/OC3_smoke_p6
```

### Resume and Transfer

Resume using the same config, mission selection, device, seed and step-budget overrides,
adding `--checkpoint <checkpoint_dir>/oc3_latest.pt`. The bundle restores library,
private networks, optimizer states, random-generator states and progress counters.
**Simulator episodes restart:** old recurrent states are never attached to new
layouts, and this is not a bitwise continuation of an interrupted simulation.
Only completed rounds are checkpointed. Existing campaign directories reject
accidental fresh starts.

`option_library.pt` exports the full learned motor/attention mapping and its input
contract. For Phase 4, freeze it and train new task-specific networks:

```bash
python scripts/train_oc3.py --missions DirGate --transfer checkpoints/OC3_without_DirGate_p6/option_library.pt --headless --log_dir runs/OC3_transfer_DirGate_p6 --checkpoint_dir checkpoints/OC3_transfer_DirGate_p6
```

The transfer command rejects a mission already used to learn the source library.
All-five pretraining cannot substantiate unseen-mission transfer. A complete
leave-one-out study learns a fresh four-mission library for each held-out mission.
Six available slots do not imply six useful or interpretable skills; assess
option-removal sensitivity and frozen transfer, not occupancy alone.

Each final `<mission>/option_critic_2_final.pt` is an inference export usable with
the existing `play.py` and matching `configs/OC2-mini_<mission>_cyclamen.yaml`.
Do not resume OC2 training from these exports; resume OC3 from its bundle.

### HPC and Diagnostics

```bash
# Ten independent all-five libraries.
sbatch scripts/hpc/train_oc3.slurm

# Ten independent libraries excluding Directional Gate.
sbatch scripts/hpc/train_oc3.slurm DirGate

python scripts/validate_oc3.py
tensorboard --logdir runs/OC3_cyclamen_v1_p6
```

Task subdirectories log unscaled episode/group returns, option usage, mean termination
probability, termination-event rate, **actual option-ID change rate**, wheel
clipping/noise, losses and gradient norms. The `shared` subdirectory records
aggregate progress and global actor early stops. Each task has a `worker.log`.
Startup/worker failures abort the campaign; they are not silently skipped.
The main error log includes the failed worker's PID, exit code, pending command
and last log lines. Native fatal-signal tracebacks are enabled where supported.
An EOF alone only means that the worker connection closed; inspect its output
and Slurm accounting before attributing it to RAM, VRAM or a simulator crash.
`#SBATCH --mem=48G` is the whole job's host RAM allocation, not GPU VRAM or RAM
per mission. The multiple Isaac processes share that job allocation.

`worker_threads` now limits PyTorch and the Kit tasking, TBB and physics pools.
BLAS/OpenMP and default Rayon/Tokio pool budgets are set **before spawning** each
worker, so imports during multiprocessing startup inherit them. PyTorch inter-op
parallelism is one. These are per-pool budgets, not a cap on all OS threads;
Isaac still creates auxiliary threads, and native libraries can override defaults.
The worker log records the effective Kit settings and, on Linux, its thread count
and `RLIMIT_NPROC`. No host limits, Slurm resources or learning objectives are changed.

The cluster failure `failed to spawn thread: ... code: 11 ... Resource temporarily
unavailable` followed by `SIGABRT` occurs in Omniverse Client startup, before the
mission is created. This confirms thread-creation failure, not which OS limit was
hit. The previous launcher limited only PyTorch; unrestricted native pools from
multiple Isaac instances could exhaust thread/process resources. The explicit
pool budgets address that omission. A cluster pilot is still required; if it fails
again, retain the log and ask the administrators to inspect the job/user PID and
thread limits rather than blindly increasing the RAM request.

```bash
# Replace these IDs/paths with those printed by the failed job.
sacct -j <array_job>_<seed> --format=JobID,State,ExitCode,ReqMem,MaxRSS,Elapsed
tail -n 150 runs/<campaign>/<mission>/worker.log
```

Preserve failed run directories when investigating. A fresh launch into an
existing campaign is rejected even if startup failed; use new output directories
or move the failed campaign directories aside. Resume from an OC3 bundle only
when a completed-round checkpoint exists.

The return tags retain OC2's definitions. In occupancy missions these can be
time-accumulated occupancy, not a final robot count; compare within each mission
and use the evaluation scripts for the benchmark's final performance metric.

## Sensor Suite

Each e-puck has:

- Differential-drive kinematics matching `Epuck.cs`: wheelbase 0.055 m and max wheel speed 0.16 m/s.
- 8 IR proximity sensors, range 0.10 m
- 8 directional light sensors using the Unity mission light intensity (1000), disabled in XOR and Homing
- 3 ground sensors returning grey, white, or black
- Range-and-bearing neighborhood sensing, range 0.60 m with Unity-style line-of-sight and packet loss

For GUI inspection, add these keys under a config `environment:` block:

```yaml
debug_visual_sensors: true
sensor_visual_robot_index: -1   # -1 shows all env-0 robots
sensor_visual_rab_ring_segments: 48
```

Then run `scripts/play.py` with `--exact-env` and without `--headless`. The live overlay draws proximity rays, light rays, RAB range rings, visible RAB neighbor links, and three ground-channel dots colored black, grey, or white. For the lightweight viewer, pass `--show-sensors`; its overlay is sampled at 10 Hz by default while robot animation remains at 60 Hz.

For manual IsaacSim inspection, run:

```bash
python scripts/manual_control_isaac.py --task SwarmACB-DirectionalGate-v0 --show-sensors --sensor-robot 0
```

Use `--sensor-robot -1` to draw the overlay for every robot.

## Installation

1. Install Isaac Lab following the
   [official guide](https://isaac-sim.github.io/IsaacLab/main/source/setup/installation/index.html).

2. Clone this repository:

   ```bash
   git clone https://github.com/ilgha/SwarmACB-isaaclab.git
   cd SwarmACB-isaaclab
   ```

3. Install the extension in editable mode:

   ```bash
   python -m pip install -e source/SwarmACB_isaac
   ```

On Windows/RTX 50-series machines, the scripts automatically add the Isaac Sim
Kit arguments that avoid the Vulkan startup crash:

```text
--/app/vulkan=false --/crashreporter/preserveDump=true
```

## Training

Use the YAML configs:

```bash
python scripts/train.py --config configs/DirGate_cyclamen.yaml --headless
python scripts/train.py --config configs/XOR_cyclamen.yaml --headless
python scripts/train.py --config configs/Homing_cyclamen.yaml --headless
python scripts/train.py --config configs/Foraging_cyclamen.yaml --headless
python scripts/train.py --config configs/Sheltering_cyclamen.yaml --headless
```

Train the fixed-option Option-Critic phase-1 controller:

```bash
python scripts/train.py --config configs/OC_DirGate_cyclamen.yaml --headless
python scripts/train.py --config configs/OC_XOR_cyclamen.yaml --headless
python scripts/train.py --config configs/OC_Homing_cyclamen.yaml --headless
python scripts/train.py --config configs/OC_Foraging_cyclamen.yaml --headless
python scripts/train.py --config configs/OC_Sheltering_cyclamen.yaml --headless
```

Train the learned-option Option-Critic phase-2 controller:

```bash
python scripts/train.py --config configs/OC2_DirGate_cyclamen.yaml --headless
python scripts/train.py --config configs/OC2_XOR_cyclamen.yaml --headless
python scripts/train.py --config configs/OC2_Homing_cyclamen.yaml --headless
python scripts/train.py --config configs/OC2_Foraging_cyclamen.yaml --headless
python scripts/train.py --config configs/OC2_Sheltering_cyclamen.yaml --headless
```

Run the otherwise identical two-option ablation with the `OC2-2` configs:

```bash
python scripts/train.py --config configs/OC2-2_DirGate_cyclamen.yaml --headless
python scripts/train.py --config configs/OC2-2_XOR_cyclamen.yaml --headless
python scripts/train.py --config configs/OC2-2_Homing_cyclamen.yaml --headless
python scripts/train.py --config configs/OC2-2_Foraging_cyclamen.yaml --headless
python scripts/train.py --config configs/OC2-2_Sheltering_cyclamen.yaml --headless
```

Submit ten independent Phase 2 designs per mission on the cluster with
`scripts/hpc/train_oc2_<mission>.slurm`, for example:

```bash
sbatch scripts/hpc/train_oc2_dirgate.slurm
```

The corrected launchers write to `OC2_<mission>_cyclamen_aoc_v7_p6_hpc_<seed>`
run and checkpoint directories so their fresh experiments cannot mix with
legacy OC2 TensorBoard events or checkpoints.

The OC2-2 launchers follow `scripts/hpc/train_oc2_2_<mission>.slurm` and write
to `OC2-2_<mission>_cyclamen_aoc_v7_p6_hpc_<seed>`. For example:

```bash
sbatch scripts/hpc/train_oc2_2_dirgate.slurm
```

HPC training uses the base Isaac Sim SIF plus the bound repository and
`.syslibs`; it does not mount the legacy ext3 overlay by default. This avoids
intermittent `fuse2fs failed to mount ... in 10s` failures when many array jobs
start together. The common launcher retries failures that happen before the
container command starts (five attempts by default), while Python or training
failures are reported immediately and are never restarted. It also uses a clean
container environment, preserves the allocated CUDA device, and accepts the
Omniverse Kit EULA through `OMNI_KIT_ACCEPT_EULA`. Override the launch policy
with `APPTAINER_LAUNCH_ATTEMPTS` and `APPTAINER_RETRY_DELAY`. A custom image
that genuinely needs the old overlay can opt in with
`HPC_USE_OVERLAY=1` and, optionally, `OVERLAY=/path/to/overlay.img`.

Or override the task and variant from the command line:

```bash
python scripts/train.py --task SwarmACB-Foraging-v0 --variant tulip --headless
python scripts/train.py --task SwarmACB-SCA-v0 --variant cyclamen --num_envs 5 --headless
```

Useful smoke test:

```bash
python scripts/train.py --config configs/Sheltering_cyclamen.yaml --headless --total_timesteps 2000 --num_envs 1 --log_dir runs/Sheltering_smoke --checkpoint_dir checkpoints/Sheltering_smoke
python scripts/train.py --config configs/OC_Sheltering_cyclamen.yaml --headless --total_timesteps 2000 --num_envs 1 --log_dir runs/OC_Sheltering_smoke --checkpoint_dir checkpoints/OC_Sheltering_smoke
python scripts/train.py --config configs/OC2_Sheltering_cyclamen.yaml --headless --total_timesteps 2000 --num_envs 1 --log_dir runs/OC2_Sheltering_smoke --checkpoint_dir checkpoints/OC2_Sheltering_smoke
```

## Evaluation

Evaluate the full IsaacLab environment exactly:

```bash
python scripts/play.py --config configs/DirGate_cyclamen.yaml --checkpoint checkpoints/DirGate_cyclamen_p6/poca_final.pt --exact-env --num_envs 1 --num_episodes 10 --deterministic
python scripts/play.py --config configs/OC_DirGate_cyclamen.yaml --checkpoint checkpoints/OC_DirGate_cyclamen_p6/option_critic_final.pt --exact-env --num_envs 1 --num_episodes 10
python scripts/play.py --config configs/OC2_DirGate_cyclamen.yaml --checkpoint checkpoints/OC2_DirGate_cyclamen_p6/option_critic_2_final.pt --exact-env --num_envs 1 --num_episodes 10
```

Use stochastic playback for the primary Option-Critic evaluation. Its learned
termination probability is Bernoulli-sampled during training. Passing
`--deterministic` thresholds termination at `0.5`, which is useful only as a
diagnostic.

GUI playback uses the lightweight Isaac viewport by default. It reproduces the
mission kinematics and sensors without advancing an unused PhysX scene, batches
policy inference across all robots, and updates the visible swarm through one
USD point instancer:

```bash
python scripts/play.py --config configs/Sheltering_cyclamen.yaml --checkpoint checkpoints/Sheltering_cyclamen_p6/poca_final.pt --deterministic
python scripts/play.py --config configs/Sheltering_cyclamen.yaml --checkpoint checkpoints/Sheltering_cyclamen_p6/poca_final.pt --show-sensors --sensor-robot 0 --deterministic
```

`--fast-viewer` remains as a compatibility alias. Use `--exact-env` whenever
the full IsaacLab physics/environment implementation itself is under test.

Compare behavior-module usage for the 10 classical Cyclamen controllers and
the 10 fixed-option OC-Cyclamen controllers in headless mode:

```bash
python scripts/evaluate_behavior_time.py --mission dirgate --checkpoint-root checkpoints
python scripts/evaluate_behavior_time.py --mission xor --checkpoint-root checkpoints
python scripts/evaluate_behavior_time.py --mission homing --checkpoint-root checkpoints
python scripts/evaluate_behavior_time.py --mission foraging --checkpoint-root checkpoints
python scripts/evaluate_behavior_time.py --mission sheltering --checkpoint-root checkpoints
```

The default directory is `analysis/<mission>_behavior_time_p6_<methods>/`.
Use separate output directories for ablations. The evaluator writes a
checkpoint and scenario manifest, verifies task, controller type, clock and
budget, and requires final checkpoints by default. `--expected-revision SHA`
also checks the training commit. Use `--allow-partial` only for exploratory
measurements with a different budget or fallback to a numbered save.
For archived models, specify `--allow-legacy` **and** their original patterns:

```bash
python scripts/evaluate_behavior_time.py --mission dirgate --allow-legacy --classical-pattern "DirGate_cyclamen_hpc_{index}/poca_final.pt" --oc-pattern "OC_DirGate_cyclamen_v8_hpc_{index}/option_critic_final.pt" --output-dir analysis/dirgate_archived_on_p6
```

For matched comparisons use the same seed, episode count and device. The
evaluator repeats the same starts for every controller, uses independent
streams for packet loss, turn durations and policy sampling, and hashes
starting poses as `scenario_id`. The batch size is reduced to an exact divisor
of the controller count when necessary. Use the exact registered simulator
for measurements; the fast GUI is a separate qualitative preview.

Switch rate counts changed IDs divided by eligible transitions, not decisions.
First choices and episode resets are excluded. Termination can reselect the
same ID; only an actual change ends a dwell segment. A 120 s trial with 20
robots and 240 decisions each has 4,780 eligible transitions. Dwell includes
the final segment and is measured in simulated seconds. Training duration
metrics use decisions and clip segments at rollout boundaries. OC2 selector
KL and greedy flips compare frozen and current Q selectors at the collection
epsilon; KL uses a numerical floor at zero exploration. The PPO stop remains
based on wheel-action KL. Effective selector count is distinct from the
effective count computed from executed option occupancy.

For speed, controller and episode replicas are evaluated concurrently in one
vectorized IsaacLab environment. Use `--episodes-per-checkpoint N` for repeated
matched scenarios and `--batch-size N` to limit concurrent controllers. The
CSV output includes one row per episode and a `controller_summary.csv` that
averages episodes within each independently trained checkpoint. Use the latter
as the statistical unit. Dandelion and OC2 use continuous wheel actions and
must be evaluated separately from the discrete Cyclamen/OC1 environment.
Use `--deterministic` for argmax actions and thresholded OC terminations;
the default is stochastic playback, matching `scripts/play.py`.

Run the complete Directional Gate Option-Critic validation battery with 20
matched stochastic episodes for each of 10 checkpoints:

```bash
python scripts/run_option_critic_validation.py --mission dirgate --checkpoint-root checkpoints --output-root analysis/dirgate_option_critic_tests_p6
```

The battery evaluates Dandelion, Cyclamen, learned/disabled/fixed termination
for OC1 and OC2, and all six OC2 options forced for a complete episode. Each
condition is isolated under `raw/`; consolidated tables, figures, paired tests,
and `REPORT.md` are written under `report/`. The report checks scenario IDs
and separates best-option selection (even episode indices) from testing
(odd indices). Its same-sample best forced option is descriptive only.
Use at least two episodes for the split. Add `--skip-existing` to resume
without rerunning completed conditions. Rebuild only the consolidated report
with:

```bash
python scripts/report_option_critic_validation.py --input-root analysis/dirgate_option_critic_tests_p6
```

GUI playback keeps normal viewport fidelity by default: native resolution,
scene materials, a 60 Hz swarm animation, and the terminal/editor status HUD.
The lightweight viewer advances robot motion at 10 Hz. Policies make a new
decision at 2 Hz, matching Unity's five-update `DecisionRequester` period, and
the selected action is retained between decisions. Sensor debug geometry is
refreshed at 10 Hz instead of rebuilding it every rendered frame.

The default `--gui-performance-preset same` disables VSync/rate-limit sleeps and
RTX eco mode without changing materials or resolution. The lightweight viewer
also enables Isaac's asynchronous render thread. Use
`--gui-async-rendering off` if a driver or Isaac Sim version shows stale USD
updates, `--gui-performance-preset off` for entirely stock Kit behavior, or
`--gui-performance-preset fast` for rendering-side quality/performance tweaks.

Playback is paced to real time by default. `--playback-speed 2` runs at twice
real time when the machine can sustain it, while `--playback-speed 0` removes
the pacer for maximum throughput. `--sim-hz 120` can provide a smoother
high-refresh animation; it does not increase the policy decision frequency.

Use these flags when you need a more aggressive speed profile:

```bash
# Faster GUI if the viewport is still lagging
python scripts/play.py --config configs/DirGate_dandelion.yaml --checkpoint checkpoints/DirGate_dandelion_p6/poca_final.pt --gui-performance-preset fast --gui-resolution 640x360 --gui-texture-budget 0.25 --sim-hz 60 --deterministic

# Maximum viewport speed, at the cost of material/color fidelity
python scripts/play.py --config configs/DirGate_dandelion.yaml --checkpoint checkpoints/DirGate_dandelion_p6/poca_final.pt --gui-performance-preset fast --gui-disable-materials --gui-resolution 640x360 --sim-hz 60 --deterministic
```

The same GUI flags work with `scripts/manual_control_isaac.py`. If Isaac Sim
over-subscribes a many-core CPU, try `--gui-cpu-threads 16`. The lightweight
viewer defaults its small CPU policy workload to one PyTorch thread; set
`--viewer-torch-threads 0` to leave PyTorch's global setting unchanged.

## Manual Mission Checks

Pygame viewer, without Isaac Sim:

```bash
python scripts/manual_control.py --task SwarmACB-XOR-v0
python scripts/manual_control.py --task SwarmACB-Homing-v0
python scripts/manual_control.py --task SwarmACB-Foraging-v0
python scripts/manual_control.py --task SwarmACB-SCA-v0
python scripts/manual_control.py --task SwarmACB-DirectionalGate-v0
```

Isaac Sim viewport viewer:

```bash
python scripts/manual_control_isaac.py --task SwarmACB-XOR-v0
python scripts/manual_control_isaac.py --task SwarmACB-Homing-v0
python scripts/manual_control_isaac.py --task SwarmACB-Foraging-v0
python scripts/manual_control_isaac.py --task SwarmACB-SCA-v0
python scripts/manual_control_isaac.py --task SwarmACB-DirectionalGate-v0
```

Keyboard controls:

```text
Z / Up       forward
S / Down     backward
Q / Left     turn left
D / Right    turn right
A            stop
R            reset
Esc          quit
Numpad 0-5   set behavior module for the other robots
```

## TensorBoard

Local runs:

```bash
tensorboard --logdir runs/
```

For HPC runs, either copy the run directory locally or forward a port from the
cluster login node:

```bash
ssh -L 6006:localhost:6006 user@cluster
tensorboard --logdir /path/to/SwarmACB-isaaclab/runs --host 127.0.0.1 --port 6006
```

Then open `http://localhost:6006`.

## Configuration

Training is configured through ML-Agents-style YAML files:

```yaml
behaviors:
  Sheltering_cyclamen:
    task: SwarmACB-Sheltering-v0
    variant: cyclamen
    trainer_type: poca
    hyperparameters:
      batch_size: 2048
      learning_rate: 0.0003
    network_settings:
      hidden_units: 128
      num_layers: 1
      memory:
        memory_size: 128
        sequence_length: 128
    max_steps: 180000000
    time_horizon: 1000
    environment:
      num_envs: 5
      decision_period: 5
      episode_length_s: 180.0
```

For Unity-source timing, one Isaac environment update reproduces one Unity
`FixedUpdate` displacement and the policy action is retained for five updates.
This matches the serialized Epuck `DecisionRequester` (`DecisionPeriod: 5`) and
the archived training logs, which report 239/359 completed policy decisions for
1200/1800-update episodes. The `dt: 0.1` value keeps the benchmark's displayed
duration at 120/180 seconds; `decision_period` controls the learned MDP cadence,
not the number of environment updates.

`max_steps` counts individual robot decisions, as ML-Agents does. With 20
robots, five parallel environments, and 5000 episode cycles per environment,
use 120,000,000 for 120 s missions (Directional Gate and Homing) and
180,000,000 for 180 s missions (XOR, Foraging, and Sheltering).

Fixed-option Option-Critic configs use the same layout with
`trainer_type: option_critic`:

```yaml
behaviors:
  OC_Sheltering_cyclamen:
    task: SwarmACB-Sheltering-v0
    variant: cyclamen
    trainer_type: option_critic
    hyperparameters:
      learning_rate: 0.0003
      termination_penalty: 0.01
      termination_coef: 0.1
      termination_entropy_coef: 0.001
      option_value_coef: 0.5
      baseline_coef: 0.25
    network_settings:
      hidden_units: 128
      num_layers: 1
      num_options: 6
      memory:
        memory_size: 128
        sequence_length: 128
```

Learned-option Phase 2 configs use `trainer_type: learned_option_critic`.
`num_options` controls the number of policies learned from scratch. The
six-option OC2 configs set it to `6`; the controlled OC2-2 configs set it to
`2` and leave every other field unchanged:

```yaml
behaviors:
  OC2_Sheltering_cyclamen:
    task: SwarmACB-Sheltering-v0
    variant: cyclamen
    trainer_type: learned_option_critic
    hyperparameters:
      batch_size: 2048
      learning_rate: 0.0003
      actor_learning_rate: 0.0003
      beta: 0.005
      intra_option_coef: 1.0
      selector_coef: 0.0
      local_option_value_coef: 0.5
      option_entropy_coef: 0.0
      option_balance_coef: 0.0
      option_balance_final_coef: 0.0
      termination_penalty: 0.0
      termination_coef: 1.0
      termination_entropy_coef: 0.0
      initial_termination_probability: 0.27
      termination_prior_probability: 0.05
      termination_prior_coef: 0.0
      termination_prior_final_coef: 0.0
      action_baseline_coef: 0.25
      option_value_coef: 0.5
      option_baseline_coef: 0.25
      attention_diversity_coef: 0.002
      attention_temporal_coef: 0.001
      initial_log_std: 0.0
      max_grad_norm: 10.0
      actor_max_grad_norm: 1.0
      target_kl: 0.01
      adaptive_actor_lr: false
      fused_optimizer: true
      matmul_precision: high
      option_epsilon_start: 1.0
      option_epsilon_final: 0.1
      option_epsilon_schedule: linear
      option_epsilon_decay_fraction: 0.1
    network_settings:
      hidden_units: 128
      num_layers: 1
      option_hidden_units: 128
      option_num_layers: 1
      num_options: 6
      memory:
        memory_size: 128
        option_memory_size: 128
        sequence_length: 128
    critic_settings:
      hidden_units: 128
      num_layers: 1
      num_heads: 4
```

Protocol p6 retains the default Unity-derived timing and architecture for
classical Cyclamen and Phase 1. OC2 architecture version 4 is its hierarchical extension:
all actor, option, and critic paths use `128 x 1`, and learned intra-option
policies independently produce the two primitive wheel commands. No predefined
Cyclamen behavior module is called by OC2. Training checkpoints use schema
version 7. Older actors can still be viewed, but older training schemas cannot
be resumed as version-4/schema-7 training. Start corrected OC2 runs from fresh
weights and keep them in the `_aoc_v7_p6_hpc_` run directories.

Before submitting the full HPC matrix, run the dependency-light parity audit:

```bash
python scripts/validate_paper_parity.py
python scripts/validate_oc2_architecture.py
python scripts/validate_oc2_training.py
python scripts/validate_oc1_training.py
```

The first command validates 50 single-task, two OC3 and one OC4 YAML files, experiment budgets, resolved
network sizes, recurrent semantics, and sensitive mission constants. The OC2
validator additionally checks tensor shapes, recurrent step/sequence parity,
attention gradients to all option outputs, two- and six-option continuous wheel
policies, the signs of the termination theorem, and exact immutable
frozen-policy replay.
The training regression tests additionally exercise option-conditioned returns,
next-peer termination credit, timeouts versus true terminals, pre-reset sensor
capture, recurrent cutoffs, real optimizer updates with 20 robots and two/six
options in a synthetic environment, and checkpoint compatibility. These checks
do not substitute for an Isaac Sim smoke run or a multi-seed learning experiment.
The OC1 tests cover the corresponding fixed-module update, detached termination
credit, old-manager playback compatibility, and agreement with OC2's corrected
return operator.

The HPC array launcher passes `SLURM_ARRAY_TASK_ID` as `--seed`, so the ten
controllers use reproducible seeds 0 through 9. Training also follows the
ML-Agents update-buffer rule: complete `time_horizon` or terminal trajectories
are accumulated until `buffer_size` is exceeded before each update.

CLI arguments override YAML values, including `--task`, `--variant`,
`--num_envs`, `--total_timesteps`, `--seed`, `--log_dir`, and
`--checkpoint_dir`.

## License

BSD-3-Clause
