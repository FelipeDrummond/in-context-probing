"""Isaac Lab terms for the ball-lift env: write hidden properties to PhysX and expose them as privileged obs."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.assets import RigidObject
from isaaclab.managers import EventTermCfg, ManagerTermBase, SceneEntityCfg

from .hidden import FRICTION, MASS, StageACfg, StageBCfg, sample_hidden

if TYPE_CHECKING:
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
