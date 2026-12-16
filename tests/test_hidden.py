import torch

from icp.envs.ball_lift.hidden import FRAGILE, FRICTION, MASS, StageACfg, StageBCfg, sample_hidden


def _gen(seed: int = 0) -> torch.Generator:
  return torch.Generator().manual_seed(seed)


def test_stage_a_within_ranges_and_never_fragile():
  cfg = StageACfg(mass_range=(0.1, 0.5), friction_range=(0.4, 0.9))
  h = sample_hidden(cfg, 10_000, generator=_gen())
  assert h.shape == (10_000, 3) and h.dtype == torch.float32
  assert h[:, MASS].min() >= 0.1 and h[:, MASS].max() <= 0.5
  assert h[:, FRICTION].min() >= 0.4 and h[:, FRICTION].max() <= 0.9
  assert (h[:, FRAGILE] == 0).all()
  # Mass and friction are drawn independently (correlation near zero).
  assert abs(torch.corrcoef(h[:, :2].T)[0, 1]) < 0.05


def test_stage_b_is_binary_and_mass_matches_type():
  cfg = StageBCfg(heavy_mass=1.0, fragile_mass=0.1, friction=0.8, p_fragile=0.3)
  h = sample_hidden(cfg, 20_000, generator=_gen())
  fragile = h[:, FRAGILE] == 1
  assert set(h[:, FRAGILE].unique().tolist()) == {0.0, 1.0}
  assert abs(fragile.float().mean().item() - 0.3) < 0.02
  assert torch.allclose(h[fragile, MASS], torch.tensor(0.1))
  assert torch.allclose(h[~fragile, MASS], torch.tensor(1.0))
  assert torch.allclose(h[:, FRICTION], torch.tensor(0.8))


def test_seeded_sampling_is_reproducible():
  cfg = StageACfg()
  assert torch.equal(sample_hidden(cfg, 64, generator=_gen(3)), sample_hidden(cfg, 64, generator=_gen(3)))
