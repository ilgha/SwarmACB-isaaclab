# Copyright (c) 2025 SwarmACB Project
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration for the Directional Gate (DGT) mission environment.

All constants match the paper: dodecagonal arena, 4.91 m², 20 e-puck robots,
120 s episodes at 10 Hz, reward = K⁺ − K⁻ (correct − incorrect gate crossings).

The ``variant`` field selects among the five CASA methods:
  dandelion  → 24-dim obs, 2-dim continuous (wheel velocities)
  daisy      → 24-dim obs, 6-way discrete (behaviour module selector)
  lily       → 4-dim obs, 6-way discrete
  tulip      → 4-dim obs, 6-way discrete  (smaller network — handled by trainer)
  cyclamen   → 4-dim obs, 6-way discrete  (LSTM — handled by trainer)
"""

from __future__ import annotations

import math

from isaaclab.envs import DirectMARLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass


# ── Arena geometry ────────────────────────────────────────────────────
#  Regular dodecagon (12 sides) of area 4.91 m²
#  Area = (1/2) * n * R² * sin(2π/n)  →  R = √(2A / (n sin(2π/n)))
#  n=12: Area = 3R²  →  R = √(4.91/3) ≈ 1.279 m

_ARENA_N_SIDES = 12
_ARENA_AREA = 4.91                                       # m²
_ARENA_CIRCUMRADIUS = math.sqrt(
    2 * _ARENA_AREA / (_ARENA_N_SIDES * math.sin(2 * math.pi / _ARENA_N_SIDES))
)  # ≈ 1.279 m

# ── Number of agents ──────────────────────────────────────────────────
_NUM_AGENTS = 20

# ── Variant-dependent spaces ─────────────────────────────────────────
#  These are convenience look-ups used by the @configclass below.
_OBS_DIM = {
    "dandelion": 24,  # 8 prox + 8 light + 3 ground + 1 ztilde + 4 RAB
    "daisy":     24,
    "lily":       4,  # 3 ground + 1 ztilde
    "tulip":      4,
    "cyclamen":   4,
}
_ACT_DIM = {
    "dandelion": 2,   # continuous (left_vel, right_vel)
    "daisy":     1,   # discrete module index 0..5  (stored as int, space=1)
    "lily":      1,
    "tulip":     1,
    "cyclamen":  1,
}
_NUM_BEHAVIOR_MODULES = 6  # Unity order: stop, exploration, attraction, repulsion, phototaxis, anti-phototaxis


def _agent_names(n: int = _NUM_AGENTS) -> list[str]:
    return [f"epuck_{i}" for i in range(n)]


def _obs_spaces(variant: str, n: int = _NUM_AGENTS) -> dict[str, int]:
    d = _OBS_DIM[variant]
    return {f"epuck_{i}": d for i in range(n)}


def _act_spaces(variant: str, n: int = _NUM_AGENTS) -> dict[str, int]:
    d = _ACT_DIM[variant]
    return {f"epuck_{i}": d for i in range(n)}


# ──────────────────────────────────────────────────────────────────────

@configclass
class DirectionalGateEnvCfg(DirectMARLEnvCfg):
    """Environment config for the Directional Gate (DGT) mission."""

    # ── CASA variant ──────────────────────────────────────────────
    variant: str = "dandelion"  # "dandelion" | "daisy" | "lily" | "tulip" | "cyclamen"

    # ── Multi-agent spaces (initialised for dandelion; call update_variant()
    #    after changing ``variant`` to refresh these) ──────────────
    num_agents: int = _NUM_AGENTS
    possible_agents: list = _agent_names()
    observation_spaces: dict = _obs_spaces("dandelion")
    action_spaces: dict = _act_spaces("dandelion")
    state_space: int = -1  # critic state is computed separately by the trainer

    # Whether actions are discrete (for POCA trainer)
    discrete_actions: bool = False
    num_actions: int = _NUM_BEHAVIOR_MODULES  # only used when discrete_actions=True
    full_policy_observations: bool = False

    # ── Simulation ────────────────────────────────────────────────
    deadline_mode: str = "interrupted"  # Unity compatibility; "terminal" ends the return.
    decimation: int = 1            # physics steps per control step
    episode_length_s: float = 120.0  # 120 s (T=120s in paper)
    sim: SimulationCfg = SimulationCfg(
        dt=0.1,              # 10 Hz control frequency (paper: f=10 Hz)
        render_interval=1,
        gravity=(0.0, 0.0, -9.81),
    )

    # ── Scene ─────────────────────────────────────────────────────
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=5,           # paper: 5 parallel envs during training
        env_spacing=4.0,      # enough for arena diameter ~2.56 m
        replicate_physics=True,
    )

    # ── Arena ─────────────────────────────────────────────────────
    arena_num_sides: int = _ARENA_N_SIDES
    arena_area: float = _ARENA_AREA
    arena_circumradius: float = _ARENA_CIRCUMRADIUS   # ≈ 1.279 m
    # Unity PerAgentState5DSensor uses radius=12 in the 10x-scaled scene.
    critic_state_radius: float = 1.20
    arena_wall_height: float = 0.08                    # visual wall height
    arena_wall_thickness: float = 0.01

    # ── E-puck robot ──────────────────────────────────────────────
    robot_radius: float = 0.035     # m (e-puck body radius)
    robot_height: float = 0.05      # m (visual cylinder height)
    robot_mass: float = 0.190       # kg (~190 g with battery)
    max_wheel_speed: float = 0.16   # m/s (Unity Epuck.cs maxWheelSpeed)
    wheelbase: float = 0.055        # m (Unity Epuck.cs wheelBase after 10x model scaling)
    collision_solver_iterations: int = 4
    wall_contact_epsilon: float = 1e-4
    internal_wall_thickness: float = 0.01

    # ── Sensor parameters ─────────────────────────────────────────
    prox_range: float = 0.10        # IR proximity sensor range (m)
    rab_range: float = 0.60         # range-and-bearing detection radius (m)
    rab_loss_probability: float = 0.85
    unity_unit_scale_m: float = 0.10
    light_threshold: float = 0.2    # min reading to register light
    light_intensity: float = 1000.0   # Unity mission light prefab intensity

    # Unity-style spawning rectangle, scaled by 0.1 from scene units.
    spawn_area_center: tuple = (0.0, 0.0)
    spawn_area_size: tuple = (2.4, 2.4)
    # DirGateEnvController rejects samples outside its 12-unit circle.
    spawn_circle_radius: float = 1.2
    spawn_max_attempts: int = 100

    # Optional GUI sensor visualization for manual IsaacSim inspection.
    debug_visual_sensors: bool = False
    sensor_visual_robot_index: int = -1  # -1 = all env-0 robots
    sensor_visual_rab_ring_segments: int = 48

    # ── Ground zones (Directional Gate) ───────────────────────────
    #  Arena coordinates: origin at arena center, +Y = north.
    #  Positions are computed from the north arena wall inward.
    #  North inradius ≈ R*cos(π/12) ≈ 1.236 m.
    #
    #  Black corridor: 0.50 m wide × 1.06 m long, touching N wall
    #    x ∈ [−0.25, 0.25], y ∈ [north_inradius−1.06, north_inradius]
    #  White gate: 0.45 m wide × 0.33 m long, directly south
    #    x ∈ [−0.225, 0.225], y ∈ [corr_south−0.33, corr_south]
    #  Two side walls: 0.50 m long vertical barriers at x = ± 0.25
    #    from gate_south to gate_south + 0.50
    #  Everything else: grey (default arena floor)
    corridor_width: float = 0.50
    corridor_length: float = 1.06
    gate_width: float = 0.45
    gate_length: float = 0.33
    side_wall_length: float = 0.50

    # ── Light source ──────────────────────────────────────────────
    #  At south edge of arena, just outside the wall.
    light_position: tuple = (0.0, -1.5, 0.0)
    has_light: bool = True

    # ── Reward ────────────────────────────────────────────────────
    #  r(t) = K⁺(t) − K⁻(t)  (paper)
    #  No reward shaping.

    # ── Behaviour module parameters (ACB variants) ────────────────
    alpha_parameter: float = 5.0   # alphaParameter used in GetAttractionVectorToNeighbors
                                   # and repulsion (matches Unity Epuck.cs)

    # ──────────────────────────────────────────────────────────────

    def update_variant(self, variant: str):
        """Reconfigure spaces after changing the CASA variant.

        Call this after setting ``self.variant = "lily"`` (etc.) to
        keep observation_spaces and action_spaces in sync.
        """
        self.variant = variant
        self.observation_spaces = _obs_spaces(variant, self.num_agents)
        self.action_spaces = _act_spaces(variant, self.num_agents)
        self.discrete_actions = (variant != "dandelion")

    def use_continuous_actions(self, full_observations: bool = False):
        """Keep the selected observation variant but expose wheel actions.

        Learned Option-Critic Phase 2 keeps Cyclamen's compact manager memory,
        while each attended recurrent option receives the full local sensor
        vector.
        """
        self.action_spaces = _act_spaces("dandelion", self.num_agents)
        self.discrete_actions = False
        self.full_policy_observations = bool(full_observations)
        if self.full_policy_observations:
            self.observation_spaces = _obs_spaces(
                "dandelion",
                self.num_agents,
            )
