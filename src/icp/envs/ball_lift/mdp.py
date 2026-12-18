"""Isaac Lab terms for the ball-lift env: write hidden properties to PhysX and expose them as privileged obs."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.assets import RigidObject
from isaaclab.envs.mdp.actions.actions_cfg import JointEffortActionCfg
from isaaclab.envs.mdp.actions.joint_actions import JointEffortAction
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg, TerminationTermCfg
from isaaclab.sensors import ContactSensor
from isaaclab.sim.spawners.from_files.from_files import _spawn_from_usd_file
from isaaclab.sim.utils import clone
from isaaclab.utils import configclass
from pxr import Gf, Usd, UsdGeom, UsdPhysics

from .hidden import FRAGILE, FRICTION, MASS, StageACfg, StageBCfg, sample_hidden

if TYPE_CHECKING:
  from collections.abc import Sequence

  from isaaclab.envs import ManagerBasedRLEnv


class apply_hidden_props(ManagerTermBase):
  """Reset event: sample per-env [mass, friction, fragile], write mass/inertia/friction to the sim.

  Keeps the samples in env.hidden_props (num_envs, 3) on the env device, read by `hidden_props`.
  Inertia is scaled by new mass / default mass, as in Isaac Lab's randomize_rigid_body_mass.
  """

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
    super().__init__(cfg, env)
    env.hidden_props = torch.zeros(env.num_envs, 3, device=env.device)

  def __call__(
    self, env: ManagerBasedRLEnv, env_ids: torch.Tensor | None, stage_cfg: StageACfg | StageBCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("object"),
  ) -> None:
    if env_ids is None:
      env_ids = torch.arange(env.num_envs, device=env.device)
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


def ball_grasped(env: ManagerBasedRLEnv, sensor_names: tuple[str, ...], contact_force: float) -> torch.Tensor:
  """Reward: 1 while both fingers press on the ball with more than contact_force newtons."""
  return (finger_forces(env, sensor_names) > contact_force).all(dim=-1).float()


def ball_break(env: ManagerBasedRLEnv, sensor_names: tuple[str, ...], break_force: float) -> torch.Tensor:
  """Termination: a fragile ball squeezed by either finger with more than break_force newtons.

  Only finger-ball force counts; impacts with the table never break the ball.
  """
  return (env.hidden_props[:, FRAGILE] > 0.5) & (finger_forces(env, sensor_names).amax(dim=-1) > break_force)


class ball_slip(ManagerTermBase):
  """Termination: the ball slips.

  Two cases. (1) While both fingers touch the ball (force above contact_force), the ball moves more
  than slip_distance relative to the fingertip point, measured from where the grasp began. (2) A ball
  that was grasped above lift_height falls back below drop_height (a drop).
  Heights are above the env origin; the resting ball's centre sits at about 0.022 m.
  """

  def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
    super().__init__(cfg, env)
    n = env.num_envs
    self.grasped = torch.zeros(n, dtype=torch.bool, device=env.device)
    self.lifted = torch.zeros(n, dtype=torch.bool, device=env.device)
    self.grasp_rel = torch.zeros(n, 3, device=env.device)  # ball position relative to the TCP at grasp start

  def reset(self, env_ids: Sequence[int] | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self.grasped[ids] = False
    self.lifted[ids] = False

  def __call__(
    self, env: ManagerBasedRLEnv, sensor_names: tuple[str, ...], contact_force: float, slip_distance: float,
    lift_height: float, drop_height: float,
  ) -> torch.Tensor:
    ball: RigidObject = env.scene["object"]
    rel = ball.data.root_pos_w - env.scene["ee_frame"].data.target_pos_w[:, 0]
    height = ball.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    in_grasp = (finger_forces(env, sensor_names) > contact_force).all(dim=-1)
    start = in_grasp & ~self.grasped
    self.grasp_rel[start] = rel[start]
    self.grasped = in_grasp  # losing contact ends the grasp; the next one gets a new reference
    moved = in_grasp & ((rel - self.grasp_rel).norm(dim=-1) > slip_distance)
    self.lifted |= in_grasp & (height > lift_height)
    dropped = self.lifted & (height < drop_height)
    return moved | dropped


class ball_success(ManagerTermBase):
  """Termination: success. Both fingers grip the ball (each above contact_force) with its centre above
  height for hold_steps consecutive steps. Heights are above the env origin."""

  def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
    super().__init__(cfg, env)
    self.count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

  def reset(self, env_ids: Sequence[int] | None = None) -> None:
    self.count[slice(None) if env_ids is None else env_ids] = 0

  def __call__(
    self, env: ManagerBasedRLEnv, sensor_names: tuple[str, ...], contact_force: float, height: float, hold_steps: int,
  ) -> torch.Tensor:
    ball: RigidObject = env.scene["object"]
    up = ball.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2] > height
    held = (finger_forces(env, sensor_names) > contact_force).all(dim=-1) & up
    self.count = torch.where(held, self.count + 1, 0)
    return self.count >= hold_steps


class GripForceAction(JointEffortAction):
  """One action in [-1, 1] for both fingers: each finger joint gets effort = filtered action * scale.

  A single grip force keeps the two finger forces equal. The command passes through a first-order
  low-pass filter (time constant cfg.time_constant, like a slow actuator): PPO's exploration noise is
  the same in every state, and unfiltered it put force spikes of 20 N or more on every step, so a
  fragile ball (breaks above 3 N) could never be held. The filter resets to 0 (no force) at reset.
  """

  cfg: "GripForceActionCfg"

  def __init__(self, cfg: "GripForceActionCfg", env) -> None:
    super().__init__(cfg, env)
    assert cfg.time_constant >= 0
    self._alpha = 1.0 if cfg.time_constant == 0 else min(1.0, env.step_dt / cfg.time_constant)
    self._filtered = torch.zeros(self.num_envs, 1, device=self.device)

  @property
  def action_dim(self) -> int:
    return 1

  def process_actions(self, actions: torch.Tensor) -> None:
    self._raw_actions[:] = actions
    self._filtered += self._alpha * (actions.clamp(-1.0, 1.0) - self._filtered)
    self._processed_actions = self._filtered.expand(-1, self._num_joints) * self._scale

  def reset(self, env_ids: Sequence[int] | None = None) -> None:
    super().reset(env_ids)
    self._filtered[slice(None) if env_ids is None else env_ids] = 0.0


@configclass
class GripForceActionCfg(JointEffortActionCfg):
  class_type: type = GripForceAction
  time_constant: float = 0.0  # s; 0 = no filter


# Flat finger pads, in each finger's body frame (z runs from the finger base to its tip at 0.054 m).
# The stock collision shape is a convex hull of the finger whose inner face is 2.5 mm narrower at the
# tip than at the base, and a taper squeezes a ball towards the wider end. Each pad stands 1 mm proud
# of the hull's inner face (y = 0), so the ball only touches a flat, parallel face.
PAD_SIZE = (0.018, 0.005, 0.048)
PAD_CENTER_Z = 0.029


@clone
def spawn_franka_with_pads(prim_path: str, cfg, translation=None, orientation=None, **kwargs) -> Usd.Prim:
  """Spawn the Franka from its USD file and add a box collider pad to each finger (before cloning)."""
  prim = _spawn_from_usd_file(prim_path, cfg.usd_path, cfg, translation, orientation)
  stage = prim.GetStage()
  for side, sign in (("left", 1.0), ("right", -1.0)):  # inner face: -y on the left finger, +y on the right
    pad = UsdGeom.Cube.Define(stage, f"{prim_path}/panda_{side}finger/pad")
    pad.CreateSizeAttr(1.0)
    pad.AddTranslateOp().Set(Gf.Vec3d(0.0, sign * (PAD_SIZE[1] / 2 - 0.001), PAD_CENTER_Z))
    pad.AddScaleOp().Set(Gf.Vec3f(*PAD_SIZE))
    pad.CreatePurposeAttr(UsdGeom.Tokens.guide)
    UsdPhysics.CollisionAPI.Apply(pad.GetPrim())
  return prim
