"""Isaac Lab terms for the ball-lift env: write hidden properties to PhysX and expose them as privileged obs."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from isaaclab.assets import RigidObject
from isaaclab.envs.mdp.actions.actions_cfg import JointEffortActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointEffortAction
from isaaclab.managers import CurriculumTermCfg, EventTermCfg, ManagerTermBase, SceneEntityCfg, TerminationTermCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils import configclass
from isaaclab_tasks.manager_based.manipulation.lift import mdp as lift_mdp

from icp.attempts import AttemptTracker

from .hidden import FRAGILE, FRICTION, MASS, StageACfg, StageBCfg, sample_hidden

if TYPE_CHECKING:
  from collections.abc import Sequence

  from isaaclab.envs import ManagerBasedRLEnv


class apply_hidden_props(ManagerTermBase):
  """Reset event: sample per-env [mass, friction, fragile], write mass/inertia/friction to the sim.

  Keeps the samples in env.hidden_props (num_envs, 3) on the env device, read by `hidden_props`.
  Inertia is scaled by new mass / default mass, as in Isaac Lab's randomize_rigid_body_mass.
  With attempts_per_episode > 1, env.attempts (src/icp/attempts.py) decides which resets start a new
  episode; only those envs get new properties. The others keep the same ball for their next attempt.
  """

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
    super().__init__(cfg, env)
    env.hidden_props = torch.zeros(env.num_envs, 3, device=env.device)
    env.attempts = AttemptTracker(env.num_envs, cfg.params.get("attempts_per_episode", 1), env.device)

  def __call__(
    self, env: ManagerBasedRLEnv, env_ids: torch.Tensor | None, stage_cfg: StageACfg | StageBCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("object"), attempts_per_episode: int = 1,
  ) -> None:
    if env_ids is None:
      env_ids = torch.arange(env.num_envs, device=env.device)
    success = env.termination_manager.get_term("success")[env_ids]
    env_ids = env_ids[env.attempts.on_reset(env_ids, success)]
    if len(env_ids) == 0:
      return
    h = sample_hidden(stage_cfg, len(env_ids), device=env.device)
    env.hidden_props[env_ids] = h

    asset: RigidObject = env.scene[asset_cfg.name]
    view = asset.root_physx_view
    ids = env_ids.cpu()
    h_cpu = h.cpu()

    masses = view.get_masses()  # (num_envs, 1), CPU
    masses[ids, 0] = h_cpu[:, MASS]
    view.set_masses(masses, ids)

    ratio = h_cpu[:, MASS:MASS + 1] / asset.data.default_mass[ids].cpu()  # (k, 1)
    inertias = view.get_inertias()  # (num_envs, 9), CPU
    inertias[ids] = asset.data.default_inertia[ids].cpu() * ratio
    view.set_inertias(inertias, ids)

    materials = view.get_material_properties()  # (num_envs, num_shapes, 3): static, dynamic, restitution
    materials[ids, :, 0] = h_cpu[:, FRICTION, None]
    materials[ids, :, 1] = h_cpu[:, FRICTION, None]
    view.set_material_properties(materials, ids)


def hidden_props(env: ManagerBasedRLEnv) -> torch.Tensor:
  """Privileged observation: the env's hidden [mass, friction, fragile], shape (num_envs, 3)."""
  return env.hidden_props


def finger_forces(env: ManagerBasedRLEnv, sensor_names: tuple[str, ...]) -> torch.Tensor:
  """Measured finger-ball normal force per finger (N), shape (num_envs, num_fingers)."""
  sensors: list[ContactSensor] = [env.scene.sensors[n] for n in sensor_names]
  return torch.stack([s.data.force_matrix_w[:, 0, 0].norm(dim=-1) for s in sensors], dim=-1)


def finger_contact_force(
  env: ManagerBasedRLEnv, sensor_names: tuple[str, ...], scale: float, clip: float,
) -> torch.Tensor:
  """Policy observation: measured finger-ball normal force per finger, times scale, clipped to [0, clip].

  Unclipped, contact spikes (ball wedged against the table) sent the value loss to inf in a pilot.
  """
  return (finger_forces(env, sensor_names) * scale).clamp(0.0, clip)


class ball_outcomes(ManagerTermBase):
  """Termination `success`, which also records the failure events. Failures do not end the episode.

  Success: both fingers grip the ball (each above contact_force) with its centre above height for
  hold_steps consecutive steps, and the ball is not broken.

  Failure events, one-step flags read by the outcome rewards (`failure_event`):
  - env.slip_event: (1) while both fingers touch the ball, it moves more than slip_distance relative to
    the fingertip point since the grasp began, or (2) a ball grasped above lift_height falls below
    drop_height. Each event re-arms: the moved grasp gets a new reference, the dropped ball must be lifted
    again. The ball can be grasped again after a slip.
  - env.ball_break_event: the first step a fragile ball is squeezed by either finger with more than
    break_force newtons (finger-ball force only; table impacts never break it). env.ball_broken stays set
    until the reset: a broken ball earns no lift reward and cannot succeed.

  Ending the episode on a failure would cost the policy the positive shaped reward of the remaining steps
  on top of the failure cost; in a pilot this kept it away from fragile balls even at failure cost 0.
  Heights are above the env origin; the resting cube's centre sits at about 0.021 m.
  """

  def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
    super().__init__(cfg, env)
    n, dev = env.num_envs, env.device
    self.grasped = torch.zeros(n, dtype=torch.bool, device=dev)
    self.lifted = torch.zeros(n, dtype=torch.bool, device=dev)
    self.grasp_rel = torch.zeros(n, 3, device=dev)  # ball position relative to the TCP at grasp start
    self.count = torch.zeros(n, dtype=torch.long, device=dev)
    env.slip_event = torch.zeros(n, dtype=torch.bool, device=dev)
    env.ball_break_event = torch.zeros(n, dtype=torch.bool, device=dev)
    env.ball_broken = torch.zeros(n, dtype=torch.bool, device=dev)

  def reset(self, env_ids: Sequence[int] | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self.grasped[ids] = False
    self.lifted[ids] = False
    self.count[ids] = 0
    self._env.ball_broken[ids] = False

  def __call__(
    self, env: ManagerBasedRLEnv, sensor_names: tuple[str, ...], contact_force: float, slip_distance: float,
    lift_height: float, drop_height: float, break_force: float, height: float, hold_steps: int,
  ) -> torch.Tensor:
    ball: RigidObject = env.scene["object"]
    forces = finger_forces(env, sensor_names)  # (num_envs, num_fingers)
    rel = ball.data.root_pos_w - env.scene["ee_frame"].data.target_pos_w[:, 0]
    z = ball.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]

    crushed = (env.hidden_props[:, FRAGILE] > 0.5) & (forces.amax(dim=-1) > break_force)
    env.ball_break_event = crushed & ~env.ball_broken
    env.ball_broken |= crushed

    in_grasp = (forces > contact_force).all(dim=-1)
    start = in_grasp & ~self.grasped
    self.grasp_rel[start] = rel[start]
    self.grasped = in_grasp  # losing contact ends the grasp; the next one gets a new reference
    moved = in_grasp & ((rel - self.grasp_rel).norm(dim=-1) > slip_distance)
    self.grasp_rel[moved] = rel[moved]
    self.lifted |= in_grasp & (z > lift_height)
    dropped = self.lifted & (z < drop_height)
    self.lifted &= ~dropped
    env.slip_event = moved | dropped

    held = in_grasp & (z > height) & ~env.ball_broken
    self.count = torch.where(held, self.count + 1, 0)
    return self.count >= hold_steps


def failure_event(env: ManagerBasedRLEnv, event: str) -> torch.Tensor:
  """Reward: 1 on the step of a failure event recorded by `ball_outcomes` (env.<event>), else 0."""
  return getattr(env, event).float()


def lifted_if_intact(
  env: ManagerBasedRLEnv, minimal_height: float, object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
  """Stock `object_is_lifted`, zero once the ball is broken."""
  return lift_mdp.object_is_lifted(env, minimal_height, object_cfg) * ~env.ball_broken


def goal_distance_if_intact(
  env: ManagerBasedRLEnv, std: float, minimal_height: float, command_name: str,
  robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"), object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
  """Stock `object_goal_distance`, zero once the ball is broken."""
  return lift_mdp.object_goal_distance(env, std, minimal_height, command_name, robot_cfg, object_cfg) * ~env.ball_broken


class failure_ramp(ManagerTermBase):
  """Curriculum: bring in the failure costs and the fragile ball's break force over training.

  A scale s is 0 before start_step env steps, rises linearly to 1 at end_step, and stays 1.
  - The failure-outcome reward weights are s times their configured value.
  - The break force (param of the `success` termination, mdp.ball_outcomes) is infinite while s = 0,
    then goes linearly from break_force_start to its configured value. Stage A (infinite) is unchanged.
  The configured values (read on the first call, after any override of the config) are the final ones.
  At full cost from the start, early random grips cost more than lifting earns and the policy never
  touched the cube; with fragile balls breakable from the start, the light half of the balls, which any
  grip lifts, no longer taught lifting.
  """

  def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
    super().__init__(cfg, env)
    self.weights: dict[str, float] | None = None
    self.break_force = 0.0

  def __call__(
    self, env: ManagerBasedRLEnv, env_ids: Sequence[int], term_names: tuple[str, ...], start_step: int, end_step: int,
    break_force_start: float,
  ) -> float:
    rm, outcomes = env.reward_manager, env.termination_manager.get_term_cfg("success")
    if self.weights is None:
      self.weights = {n: rm.get_term_cfg(n).weight for n in term_names}
      self.break_force = outcomes.params["break_force"]
    s = min(max((env.common_step_counter - start_step) / (end_step - start_step), 0.0), 1.0)
    for n, w in self.weights.items():
      term = rm.get_term_cfg(n)
      term.weight = w * s
      rm.set_term_cfg(n, term)
    if math.isfinite(self.break_force):
      outcomes.params["break_force"] = (
        math.inf if s == 0.0 else break_force_start + (self.break_force - break_force_start) * s
      )
    return s


class GripForceAction(JointEffortAction):
  """One action in [-1, 1] for both fingers: each finger joint gets effort = action * scale.

  A single grip force keeps the two finger forces equal.
  """

  @property
  def action_dim(self) -> int:
    return 1

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw_actions[:] = actions
    self._processed_actions = actions.clamp(-1.0, 1.0).expand(-1, self._num_joints) * self._scale


@configclass
class GripForceActionCfg(JointEffortActionCfg):
  class_type: type = GripForceAction
