"""Isaac Lab terms for task A (heft lift): the hand starts around a cube of hidden mass and fragility.

Reused from the ball-lift env: hidden properties (apply_hidden_props, hidden_props), the grip-force
action and finger contact forces.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg, JointEffortActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointEffortAction
from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction
from isaaclab.managers import ManagerTermBase, SceneEntityCfg, TerminationTermCfg
from isaaclab.utils import configclass

from icp.envs.ball_lift.hidden import FRAGILE
from icp.envs.ball_lift.mdp import finger_forces

if TYPE_CHECKING:
  from collections.abc import Sequence

  from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv


class VerticalIKAction(DifferentialInverseKinematicsAction):
  """One action in [-1, 1]: vertical speed of the fingertip point; x, y and orientation held fixed.

  The IK tracks an absolute target pose (start_pos with an integrated height, start_quat), so a heavy
  cube cannot drift or tilt the hand. The target height moves by action * scale per env step, is kept
  within [z_min, z_max] and at most max_lead from the current height (no wind-up against the table).
  """

  cfg: VerticalIKActionCfg

  def __init__(self, cfg: VerticalIKActionCfg, env: ManagerBasedEnv):
    super().__init__(cfg, env)
    assert self.cfg.controller.command_type == "pose" and not self.cfg.controller.use_relative_mode
    self._start_pos = torch.tensor(self.cfg.start_pos, device=self.device).repeat(self.num_envs, 1)
    self._start_quat = torch.tensor(self.cfg.start_quat, device=self.device).repeat(self.num_envs, 1)
    self._z_target = self._start_pos[:, 2].clone()

  @property
  def action_dim(self) -> int:
    return 1

  def process_actions(self, actions: torch.Tensor):
    self._raw_actions[:] = actions
    self._processed_actions[:] = actions * self._scale
    ee_pos, ee_quat = self._compute_frame_pose()
    z = self._z_target + self._processed_actions[:, 0]
    z = torch.minimum(torch.maximum(z, ee_pos[:, 2] - self.cfg.max_lead), ee_pos[:, 2] + self.cfg.max_lead)
    self._z_target = z.clamp(self.cfg.z_min, self.cfg.z_max)
    pos = torch.cat([self._start_pos[:, :2], self._z_target[:, None]], dim=-1)
    self._ik_controller.set_command(torch.cat([pos, self._start_quat], dim=-1), ee_pos, ee_quat)

  def reset(self, env_ids: Sequence[int] | None = None) -> None:
    super().reset(env_ids)
    ids = slice(None) if env_ids is None else env_ids
    self._z_target[ids] = self._start_pos[ids, 2]


@configclass
class VerticalIKActionCfg(DifferentialInverseKinematicsActionCfg):
  class_type: type = VerticalIKAction
  start_pos: tuple[float, float, float] = (0.5, 0.0, 0.021)  # m, robot root frame
  start_quat: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 0.0)  # (w, x, y, z): gripper down
  z_min: float = 0.015
  z_max: float = 0.30
  max_lead: float = 0.03  # m


def grip_force(action: torch.Tensor, f_min: float, f_max: float) -> torch.Tensor:
  """Grip force per finger (N) for a grip action in [-1, 1], log-spaced from f_min to f_max."""
  u = (action.clamp(-1.0, 1.0) + 1.0) / 2.0
  return torch.exp(math.log(f_min) + u * (math.log(f_max) - math.log(f_min)))


def grip_action(force: float, f_min: float, f_max: float) -> float:
  """Inverse of grip_force, for scripted policies."""
  return 2.0 * (math.log(force) - math.log(f_min)) / (math.log(f_max) - math.log(f_min)) - 1.0


class LogGripForceAction(JointEffortAction):
  """One action in [-1, 1]: closing force on each finger, log-spaced from f_min to f_max (always closing).

  Equal action steps are equal force ratios. A linear map over +-20 N gave the fragile cube's
  1-2.5 N window about 4% of the action range, and exploration never found it; here it is about 25%.
  """

  cfg: LogGripForceActionCfg

  @property
  def action_dim(self) -> int:
    return 1

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw_actions[:] = actions
    force = grip_force(actions, self.cfg.f_min, self.cfg.f_max)  # (num_envs, 1)
    self._processed_actions = -force.expand(-1, self._num_joints)  # finger joints close toward 0


@configclass
class LogGripForceActionCfg(JointEffortActionCfg):
  class_type: type = LogGripForceAction
  f_min: float = 0.5  # N
  f_max: float = 20.0  # N


def tcp_height(env: ManagerBasedRLEnv) -> torch.Tensor:
  """Fingertip point height above the env origin (m), shape (num_envs, 1)."""
  return (env.scene["ee_frame"].data.target_pos_w[:, 0, 2] - env.scene.env_origins[:, 2])[:, None]


def object_rel_tcp(env: ManagerBasedRLEnv) -> torch.Tensor:
  """Cube centre minus fingertip point, world frame (m), shape (num_envs, 3). The vision channel."""
  return env.scene["object"].data.root_pos_w - env.scene["ee_frame"].data.target_pos_w[:, 0]


def wrist_wrench(
  env: ManagerBasedRLEnv, force_scale: float, torque_scale: float, hand_cfg: SceneEntityCfg,
) -> torch.Tensor:
  """Wrench the arm's last joint passes to the hand, hand frame, scaled: [f * force_scale, tau * torque_scale].

  Shape (num_envs, 6). The robot has no gravity (stiff-PD IK config), so at rest this is the load the
  fingers carry: a wrist force/torque reading, as the real Franka estimates.
  """
  robot: Articulation = env.scene[hand_cfg.name]
  w = robot.data.body_incoming_joint_wrench_b[:, hand_cfg.body_ids[0]]  # (num_envs, 6)
  return torch.cat([w[:, :3] * force_scale, w[:, 3:] * torque_scale], dim=-1)


class heft_outcomes(ManagerTermBase):
  """Termination `success`; also keeps the per-step state the rewards read.

  - env.cube_broken: latched once a fragile cube is squeezed by either finger above break_force.
  - env.drop_event: one-step flag, a cube lifted above lift_height falls back below drop_height.
  - env.slip_event: one-step flag, while both fingers touch the cube it sinks more than slip_distance
    relative to the fingertip point since the grasp began (read by the `slip` termination). Vertical
    only: as the fingers close, the cube is pushed sideways to centre between them by more than 3 mm,
    which counted as slip when the full displacement was used.
  - success: both fingers on the cube (each above contact_force), cube centre above success_height for
    hold_steps consecutive steps, cube not broken.
  Heights are above the env origin; the resting cube's centre is at 0.021 m.
  """

  def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
    super().__init__(cfg, env)
    n, dev = env.num_envs, env.device
    self.lifted = torch.zeros(n, dtype=torch.bool, device=dev)
    self.count = torch.zeros(n, dtype=torch.long, device=dev)
    self.grasped = torch.zeros(n, dtype=torch.bool, device=dev)
    self.grasp_rel = torch.zeros(n, 3, device=dev)  # cube relative to the fingertip point at grasp start
    env.slip_event = torch.zeros(n, dtype=torch.bool, device=dev)
    env.cube_broken = torch.zeros(n, dtype=torch.bool, device=dev)
    env.drop_event = torch.zeros(n, dtype=torch.bool, device=dev)

  def reset(self, env_ids: Sequence[int] | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self.lifted[ids] = False
    self.count[ids] = 0
    self.grasped[ids] = False
    self._env.cube_broken[ids] = False

  def __call__(
    self, env: ManagerBasedRLEnv, sensor_names: tuple[str, ...], contact_force: float, break_force: float,
    lift_height: float, drop_height: float, success_height: float, hold_steps: int, slip_distance: float,
  ) -> torch.Tensor:
    cube: RigidObject = env.scene["object"]
    forces = finger_forces(env, sensor_names)  # (num_envs, 2)
    z = cube.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    env.cube_broken |= (env.hidden_props[:, FRAGILE] > 0.5) & (forces.amax(dim=-1) > break_force)
    self.lifted |= z > lift_height
    env.drop_event = self.lifted & (z < drop_height)
    self.lifted &= ~env.drop_event
    in_grasp = (forces > contact_force).all(dim=-1)
    rel = cube.data.root_pos_w - env.scene["ee_frame"].data.target_pos_w[:, 0]
    start = in_grasp & ~self.grasped
    self.grasp_rel[start] = rel[start]
    self.grasped = in_grasp  # losing contact ends the grasp; the next one gets a new reference
    env.slip_event = in_grasp & (self.grasp_rel[:, 2] - rel[:, 2] > slip_distance)
    held = in_grasp & (z > success_height) & ~env.cube_broken
    self.count = torch.where(held, self.count + 1, 0)
    return self.count >= hold_steps


def slip(env: ManagerBasedRLEnv) -> torch.Tensor:
  """Termination: the cube slipped in the grasp this step (heft_outcomes, computed just before)."""
  return env.slip_event


def lift_progress(env: ManagerBasedRLEnv, rest_height: float, success_height: float) -> torch.Tensor:
  """How far the intact cube is from resting (0) to the success height (1); 0 once broken."""
  z = env.scene["object"].data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
  return ((z - rest_height) / (success_height - rest_height)).clamp(0.0, 1.0) * ~env.cube_broken


class lift_shaping(ManagerTermBase):
  """Potential-based shaping (Ng et al. 1999) with potential = lift_progress: returns the change in
  progress since the previous step, divided by step_dt (the reward manager multiplies by step_dt).

  Every millimetre the intact cube rises pays at once, and the total over an attempt telescopes to the
  final progress, so it does not reward staying lifted and cannot compete with the success bonus however
  large the weight. Breaking the cube takes the progress back.
  """

  def __init__(self, cfg, env: ManagerBasedRLEnv):
    super().__init__(cfg, env)
    self.prev = torch.zeros(env.num_envs, device=env.device)

  def reset(self, env_ids: Sequence[int] | None = None) -> None:
    self.prev[slice(None) if env_ids is None else env_ids] = 0.0  # the cube starts resting

  def __call__(self, env: ManagerBasedRLEnv, rest_height: float, success_height: float) -> torch.Tensor:
    now = lift_progress(env, rest_height, success_height)
    delta, self.prev = now - self.prev, now
    return delta / env.step_dt


def squeeze_damage(env: ManagerBasedRLEnv, sensor_names: tuple[str, ...], soft_force: float) -> torch.Tensor:
  """Fragile cubes only: max finger force above soft_force, in units of soft_force (0 below it)."""
  excess = (finger_forces(env, sensor_names).amax(dim=-1) - soft_force).clamp_min(0.0) / soft_force
  return excess * (env.hidden_props[:, FRAGILE] > 0.5)


def drop(env: ManagerBasedRLEnv) -> torch.Tensor:
  """1 on the step a lifted cube falls back (heft_outcomes), else 0."""
  return env.drop_event.float()
