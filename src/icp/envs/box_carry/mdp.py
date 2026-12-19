"""Isaac Lab terms for the box-carry env (task B): actions, hidden contents, observations, outcomes."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation
from isaaclab.envs.mdp.actions.actions_cfg import DifferentialInverseKinematicsActionCfg, JointEffortActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointEffortAction
from isaaclab.envs.mdp.actions.task_space_actions import DifferentialInverseKinematicsAction
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg, TerminationTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply

from .asset import CONTENTS_BODY, JOINT

if TYPE_CHECKING:
  from collections.abc import Sequence

  from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv

RIGID, LOOSE, OSCILLATOR = 0, 1, 2
TYPE_NAMES = ("rigid", "loose", "oscillator")
# env.contents columns
C_TYPE, C_MASS, C_FREQ, C_ZETA, C_OFFSET = range(5)


# ---------------------------------------------------------------- actions


class PositionIKAction(DifferentialInverseKinematicsAction):
  """Three actions in [-1, 1]: velocity of the fingertip point in x, y, z (robot root frame); orientation fixed.

  The IK tracks an absolute target (integrated from start_pos, clamped to a workspace box and at most
  max_lead from the current position, so pushing into the table does not wind up).
  """

  cfg: PositionIKActionCfg

  def __init__(self, cfg: PositionIKActionCfg, env: ManagerBasedEnv):
    super().__init__(cfg, env)
    assert self.cfg.controller.command_type == "pose" and not self.cfg.controller.use_relative_mode
    self._start_pos = torch.tensor(self.cfg.start_pos, device=self.device).repeat(self.num_envs, 1)
    self._quat = torch.tensor(self.cfg.start_quat, device=self.device).repeat(self.num_envs, 1)
    self._lo = torch.tensor(self.cfg.pos_min, device=self.device)
    self._hi = torch.tensor(self.cfg.pos_max, device=self.device)
    self._target = self._start_pos.clone()

  @property
  def action_dim(self) -> int:
    return 3

  def process_actions(self, actions: torch.Tensor):
    self._raw_actions[:] = actions
    self._processed_actions[:] = actions.clamp(-1.0, 1.0) * self._scale
    ee_pos, ee_quat = self._compute_frame_pose()
    t = self._target + self._processed_actions
    t = torch.minimum(torch.maximum(t, ee_pos - self.cfg.max_lead), ee_pos + self.cfg.max_lead)
    self._target = torch.minimum(torch.maximum(t, self._lo), self._hi)
    self._ik_controller.set_command(torch.cat([self._target, self._quat], dim=-1), ee_pos, ee_quat)

  def reset(self, env_ids: Sequence[int] | None = None) -> None:
    super().reset(env_ids)
    ids = slice(None) if env_ids is None else env_ids
    self._target[ids] = self._start_pos[ids]


@configclass
class PositionIKActionCfg(DifferentialInverseKinematicsActionCfg):
  class_type: type = PositionIKAction
  start_pos: tuple[float, float, float] = (0.4, 0.0, 0.25)  # m, robot root frame
  start_quat: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 0.0)  # (w, x, y, z): gripper down
  pos_min: tuple[float, float, float] = (0.3, -0.15, 0.08)
  pos_max: tuple[float, float, float] = (0.7, 0.15, 0.35)
  max_lead: float = 0.03  # m


class ReleaseAction(JointEffortAction):
  """One action: the fingers squeeze with grip_force until the action first exceeds 0, then open for good.

  The release is latched for the rest of the episode (env.released); env.release_step is the step it
  happened (-1 before).
  """

  cfg: ReleaseActionCfg

  def __init__(self, cfg: ReleaseActionCfg, env: ManagerBasedEnv):
    super().__init__(cfg, env)
    self._env = env
    env.released = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
    env.release_step = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)

  @property
  def action_dim(self) -> int:
    return 1

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw_actions[:] = actions
    env = self._env
    new = (actions[:, 0] > 0.0) & ~env.released
    env.release_step[new] = env.episode_length_buf[new]
    env.released |= new
    effort = torch.where(env.released, self.cfg.open_force, -self.cfg.grip_force)  # joints close toward 0
    self._processed_actions = effort[:, None].expand(-1, self._num_joints)

  def reset(self, env_ids: Sequence[int] | None = None) -> None:
    super().reset(env_ids)
    ids = slice(None) if env_ids is None else env_ids
    self._env.released[ids] = False
    self._env.release_step[ids] = -1


@configclass
class ReleaseActionCfg(JointEffortActionCfg):
  class_type: type = ReleaseAction
  grip_force: float = 20.0  # N per finger
  open_force: float = 10.0  # N per finger


# ---------------------------------------------------------------- hidden contents


@configclass
class ContentsCfg:
  """Contents types, equally likely, and their parameter ranges (uniform)."""

  mass: tuple[float, float] = (0.3, 1.0)  # kg
  offset: tuple[float, float] = (-0.01, 0.01)  # m, rest position along y (rigid, oscillator)
  loose_gap: float = 0.02  # m, end stops at +-gap; the loose mass starts anywhere in between
  loose_damping: float = 1.0  # N s / m
  # Joint friction coefficient of the loose mass (PhysX: friction force = coefficient x joint constraint
  # force, about m g here). It sticks while the box hangs a little tilted and slides when shaken.
  loose_friction: float = 0.5
  freq: tuple[float, float] = (1.5, 3.0)  # Hz, oscillator
  zeta: tuple[float, float] = (0.2, 0.4)  # oscillator damping ratio
  oscillator_gap: float = 0.04  # m, end stops (rarely reached)
  rigid_gap: float = 1e-4  # m: limits this tight lock the mass to the shell


class apply_contents(ManagerTermBase):
  """Reset event: sample contents per env and write them to the box's joint and contents body.

  env.contents (num_envs, 5): [type, mass, freq, zeta, offset]; freq and zeta are 0 unless oscillator.
  """

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
    super().__init__(cfg, env)
    env.contents = torch.zeros(env.num_envs, 5, device=env.device)
    box: Articulation = env.scene[cfg.params.get("asset_cfg", SceneEntityCfg("object")).name]
    self.joint_id = box.find_joints(JOINT)[0]
    self.body_id = box.find_bodies(CONTENTS_BODY)[0][0]

  def __call__(
    self, env: ManagerBasedRLEnv, env_ids: torch.Tensor | None, contents_cfg: ContentsCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("object"),
  ) -> None:
    if env_ids is None:
      env_ids = torch.arange(env.num_envs, device=env.device)
    c, n, dev = contents_cfg, len(env_ids), env.device

    def u(lo_hi: tuple[float, float]) -> torch.Tensor:
      return lo_hi[0] + (lo_hi[1] - lo_hi[0]) * torch.rand(n, device=dev)

    kind = torch.randint(0, 3, (n,), device=dev)
    m = u(c.mass)
    offset = u(c.offset)
    freq = torch.where(kind == OSCILLATOR, u(c.freq), 0.0)
    zeta = torch.where(kind == OSCILLATOR, u(c.zeta), 0.0)
    k = m * (2 * math.pi * freq) ** 2
    damping = torch.where(kind == OSCILLATOR, 2 * zeta * torch.sqrt(k * m),
                          torch.where(kind == LOOSE, c.loose_damping, 0.0))
    gap = torch.where(kind == RIGID, c.rigid_gap, torch.where(kind == LOOSE, c.loose_gap, c.oscillator_gap))
    centre = torch.where(kind == LOOSE, 0.0, offset)
    start = torch.where(kind == LOOSE, (2 * torch.rand(n, device=dev) - 1) * c.loose_gap, offset)
    offset = torch.where(kind == LOOSE, 0.0, offset)
    env.contents[env_ids] = torch.stack([kind.float(), m, freq, zeta, offset], dim=-1)

    box: Articulation = env.scene[asset_cfg.name]
    j = self.joint_id
    box.write_joint_stiffness_to_sim(k[:, None], joint_ids=j, env_ids=env_ids)
    box.write_joint_damping_to_sim(damping[:, None], joint_ids=j, env_ids=env_ids)
    friction = torch.where(kind == LOOSE, c.loose_friction, 0.0)[:, None]
    box.write_joint_friction_coefficient_to_sim(
      friction, joint_dynamic_friction_coeff=friction, joint_ids=j, env_ids=env_ids,
    )  # the dynamic coefficient defaults to 0: a sliding mass would then never stop
    limits = torch.stack([centre - gap, centre + gap], dim=-1)[:, None, :]  # (n, 1, 2)
    box.write_joint_position_limit_to_sim(limits, joint_ids=j, env_ids=env_ids, warn_limit_violation=False)
    box.write_joint_state_to_sim(start[:, None], torch.zeros(n, 1, device=dev), joint_ids=j, env_ids=env_ids)
    box.set_joint_position_target(offset[:, None], joint_ids=j, env_ids=env_ids)

    view = box.root_physx_view
    ids = env_ids.cpu()
    masses = view.get_masses()  # (num_envs, num_bodies), CPU
    masses[ids, self.body_id] = m.cpu()
    view.set_masses(masses, ids)


def contents_obs(env: ManagerBasedRLEnv) -> torch.Tensor:
  """Privileged observation: one-hot type, mass, frequency, damping ratio, offset. Shape (num_envs, 7)."""
  kind = torch.nn.functional.one_hot(env.contents[:, C_TYPE].long(), 3).float()
  return torch.cat([kind, env.contents[:, C_MASS:]], dim=-1)


# ---------------------------------------------------------------- observations


def tcp_pos(env: ManagerBasedRLEnv) -> torch.Tensor:
  """Fingertip point relative to the env origin (m), shape (num_envs, 3)."""
  return env.scene["ee_frame"].data.target_pos_w[:, 0] - env.scene.env_origins


def box_rel_tcp(env: ManagerBasedRLEnv) -> torch.Tensor:
  """Box shell centre minus fingertip point, world frame (m), shape (num_envs, 3). Vision stand-in."""
  return env.scene["object"].data.root_pos_w - env.scene["ee_frame"].data.target_pos_w[:, 0]


def box_up(env: ManagerBasedRLEnv) -> torch.Tensor:
  """The box's own z axis in the world frame, shape (num_envs, 3); (0, 0, 1) when upright."""
  q = env.scene["object"].data.root_quat_w
  return quat_apply(q, torch.tensor([0.0, 0.0, 1.0], device=env.device).expand(q.shape[0], 3))


def released(env: ManagerBasedRLEnv) -> torch.Tensor:
  return env.released.float()[:, None]


def box_target_distance(env: ManagerBasedRLEnv, target: tuple[float, float, float]) -> torch.Tensor:
  """Distance (m) from the box centre to where it rests when placed on the target spot."""
  p = env.scene["object"].data.root_pos_w - env.scene.env_origins
  return (p - torch.tensor(target, device=env.device)).norm(dim=-1)


# ---------------------------------------------------------------- outcomes and rewards


class box_outcomes(ManagerTermBase):
  """Termination `success`; also sets env.tipped (read by the `tipped` termination).

  Success: released, upright (tilt < upright_deg), within place_tol of the resting target pose, and
  still so for hold_steps after the release. Tipped: tilt above tipped_deg at any time.
  """

  def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
    super().__init__(cfg, env)
    env.tipped = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

  def __call__(
    self, env: ManagerBasedRLEnv, target: tuple[float, float, float], place_tol: float, upright_deg: float,
    tipped_deg: float, hold_steps: int,
  ) -> torch.Tensor:
    up_z = box_up(env)[:, 2].clamp(-1.0, 1.0)
    env.tipped = up_z < math.cos(math.radians(tipped_deg))
    upright = up_z > math.cos(math.radians(upright_deg))
    near = box_target_distance(env, target) < place_tol
    held_since = env.episode_length_buf - env.release_step
    return env.released & upright & near & (held_since >= hold_steps)


def tipped(env: ManagerBasedRLEnv) -> torch.Tensor:
  """Termination: the box tilted past tipped_deg (box_outcomes, computed just before)."""
  return env.tipped


class place_shaping(ManagerTermBase):
  """Potential-based shaping: change per second of progress = 1 - distance / start distance, clamped.

  Telescopes to at most 1 over an episode (times the term weight).
  """

  def __init__(self, cfg, env: ManagerBasedRLEnv):
    super().__init__(cfg, env)
    self.prev = torch.zeros(env.num_envs, device=env.device)

  def reset(self, env_ids: Sequence[int] | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self.prev[ids] = 0.0

  def __call__(self, env: ManagerBasedRLEnv, target: tuple[float, float, float], start_distance: float):
    now = (1.0 - box_target_distance(env, target) / start_distance).clamp(0.0, 1.0)
    now = torch.where(env.tipped, 0.0, now)
    out = (now - self.prev) / env.step_dt
    self.prev = now
    return out
