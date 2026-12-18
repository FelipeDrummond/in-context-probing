"""Hidden ball properties: per-env mass, friction and fragile flag (pure torch, no simulator).

Stage A: continuous mass and friction, never fragile.
Stage B: each ball is heavy or fragile with probability 1 - p_fragile / p_fragile; friction is fixed.
"""

from dataclasses import dataclass

import torch

# Column order of the hidden-property tensor, shape (num_envs, 3).
MASS, FRICTION, FRAGILE = 0, 1, 2


@dataclass(frozen=True)
class StageACfg:
  mass_range: tuple[float, float] = (0.05, 1.0)  # kg
  friction_range: tuple[float, float] = (0.3, 1.2)


@dataclass(frozen=True)
class StageBCfg:
  heavy_mass: float = 1.0  # kg
  fragile_mass: float = 0.1  # kg
  friction: float = 0.8
  p_fragile: float = 0.5
  # A fragile object breaks when either finger's normal force exceeds this (N). Scripted check on the
  # cube (modal_apps/slip_break_check.py, 2026-12-17): fragile held 100% at 1-3 N and broke 100% above
  # 3 N; heavy slipped 100% below 8 N and held 100% at 10 N or more. No single grip force does both.
  break_force: float = 3.0


def sample_hidden(
  cfg: StageACfg | StageBCfg, n: int, device: str | torch.device = "cpu", generator: torch.Generator | None = None,
) -> torch.Tensor:
  """Sample hidden properties for n envs. Returns (n, 3) float32: [mass, friction, fragile]."""
  u = torch.rand(n, 3, device=device, generator=generator)
  out = torch.empty(n, 3, device=device)
  if isinstance(cfg, StageACfg):
    (m0, m1), (f0, f1) = cfg.mass_range, cfg.friction_range
    assert 0 < m0 <= m1 and 0 < f0 <= f1
    out[:, MASS] = m0 + (m1 - m0) * u[:, 0]
    out[:, FRICTION] = f0 + (f1 - f0) * u[:, 1]
    out[:, FRAGILE] = 0.0
  else:
    assert 0 < cfg.fragile_mass and 0 < cfg.heavy_mass and 0 <= cfg.p_fragile <= 1
    fragile = u[:, 2] < cfg.p_fragile
    out[:, MASS] = torch.where(fragile, cfg.fragile_mass, cfg.heavy_mass)
    out[:, FRICTION] = cfg.friction
    out[:, FRAGILE] = fragile.float()
  return out
