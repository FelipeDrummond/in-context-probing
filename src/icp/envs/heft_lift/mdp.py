"""Isaac Lab terms for task A (heft lift): the hand starts around a cube of hidden mass and fragility.

Reused from the ball-lift env: hidden properties (apply_hidden_props, hidden_props), the grip-force
action and finger contact forces.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg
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
  - success: both fingers on the cube (each above contact_force), cube centre above success_height for
    hold_steps consecutive steps, cube not broken.
  Heights are above the env origin; the resting cube's centre is at 0.021 m.
  """

  def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
    super().__init__(cfg, env)
    n, dev = env.num_envs, env.device
    self.lifted = torch.zeros(n, dtype=torch.bool, device=dev)
    self.count = torch.zeros(n, dtype=torch.long, device=dev)
    env.cube_broken = torch.zeros(n, dtype=torch.bool, device=dev)
    env.drop_event = torch.zeros(n, dtype=torch.bool, device=dev)

  def reset(self, env_ids: Sequence[int] | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self.lifted[ids] = False
    self.count[ids] = 0
    self._env.cube_broken[ids] = False

  def __call__(
    self, env: ManagerBasedRLEnv, sensor_names: tuple[str, ...], contact_force: float, break_force: float,
    lift_height: float, drop_height: float, success_height: float, hold_steps: int,
  ) -> torch.Tensor:
    cube: RigidObject = env.scene["object"]
    forces = finger_forces(env, sensor_names)  # (num_envs, 2)
    z = cube.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    env.cube_broken |= (env.hidden_props[:, FRAGILE] > 0.5) & (forces.amax(dim=-1) > break_force)
    self.lifted |= z > lift_height
    env.drop_event = self.lifted & (z < drop_height)
    self.lifted &= ~env.drop_event
    held = (forces > contact_force).all(dim=-1) & (z > success_height) & ~env.cube_broken
    self.count = torch.where(held, self.count + 1, 0)
    return self.count >= hold_steps


def lift_progress(env: ManagerBasedRLEnv, rest_height: float, success_height: float) -> torch.Tensor:
  """Shaped reward in [0, 1]: how far the intact cube is from resting to the success height."""
  z = env.scene["object"].data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
  return ((z - rest_height) / (success_height - rest_height)).clamp(0.0, 1.0) * ~env.cube_broken


def squeeze_damage(env: ManagerBasedRLEnv, sensor_names: tuple[str, ...], soft_force: float) -> torch.Tensor:
  """Fragile cubes only: max finger force above soft_force, in units of soft_force (0 below it)."""
  excess = (finger_forces(env, sensor_names).amax(dim=-1) - soft_force).clamp_min(0.0) / soft_force
  return excess * (env.hidden_props[:, FRAGILE] > 0.5)


def drop(env: ManagerBasedRLEnv) -> torch.Tensor:
  """1 on the step a lifted cube falls back (heft_outcomes), else 0."""
  return env.drop_event.float()
