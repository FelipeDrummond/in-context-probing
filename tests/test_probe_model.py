import numpy as np
import pytest

from icp.analysis.probe_model import action_values, simulate, solve_cell

PS = [0.1, 0.3, 0.5, 0.7, 0.9]
QS = [0.6, 0.8, 1.0]
COSTS = [0.0, 0.1, 0.5, 1.0, 3.0]
EPISODES = [dict(n_attempts=1), dict(n_attempts=4), dict(n_attempts=4, stop_on_success=True)]


def test_zero_probe_cost_always_probes():
  for p in PS:
    for c_f in COSTS:
      for ep in EPISODES:
        if ep.get("stop_on_success") and c_f == 0:
          continue  # a free failure costs nothing when a retry follows, so probing has no value
        assert solve_cell(p, 1.0, 0.0, c_f, **ep)["action"] == "heft"


def test_zero_probe_cost_noisy_heft_never_worse_than_commit():
  for p in PS:
    for q in QS:
      v = action_values(p, q, 0.0, 1.0)
      assert v["heft"] >= max(v["commit_weak"], v["commit_strong"]) - 1e-12


def test_probe_cost_above_expected_guess_loss_never_probes():
  for p in PS:
    for q in QS:
      for c_f in COSTS:
        guess_loss = (1 - max(p, 1 - p)) * (1 + c_f)
        for ep in EPISODES:
          assert solve_cell(p, q, guess_loss + 1e-6, c_f, **ep)["action"] != "heft"


def test_known_type_never_probes():
  for p in [0.0, 1.0]:
    for q in QS:
      for c_f in COSTS:
        for ep in EPISODES:
          assert solve_cell(p, q, 0.0, c_f, **ep)["action"] != "heft"


def test_uninformative_heft_never_probes():
  for p in PS:
    for c_h in COSTS:
      for c_f in COSTS:
        for ep in EPISODES:
          assert solve_cell(p, 0.5, c_h, c_f, **ep)["action"] != "heft"


def test_optimal_between_robust_and_oracle():
  for p in PS + [0.0, 1.0]:
    for q in QS + [0.5]:
      for c_h in COSTS:
        for c_f in COSTS:
          for ep in EPISODES:
            cell = solve_cell(p, q, c_h, c_f, **ep)
            assert cell["robust"] - 1e-12 <= cell["optimal"] <= cell["oracle"] + 1e-12


def test_single_attempt_perfect_heft_boundary_closed_form():
  for p in PS:
    for c_f in COSTS:
      boundary = (1 - max(p, 1 - p)) * (1 + c_f)
      assert solve_cell(p, 1.0, boundary - 1e-6, c_f)["action"] == "heft"
      assert solve_cell(p, 1.0, boundary + 1e-6, c_f)["action"] != "heft"


def test_fixed_n_decision_matches_single_attempt():
  for p in PS:
    for q in QS:
      for c_h in COSTS:
        for c_f in COSTS:
          one = solve_cell(p, q, c_h, c_f)
          four = solve_cell(p, q, c_h, c_f, n_attempts=4)
          assert one["action"] == four["action"]
          assert four["optimal"] == pytest.approx(one["optimal"] + 3)


def test_success_gap_single_attempt():
  for p in PS:
    cell = solve_cell(p, 1.0, 0.2, 1.0)
    assert cell["oracle_success"] - cell["robust_success"] == pytest.approx(1 - max(p, 1 - p))


@pytest.mark.parametrize("ep", EPISODES)
def test_monte_carlo_matches_exact(ep):
  rng = np.random.default_rng(0)
  for p, q, c_h, c_f in [(0.5, 0.8, 0.1, 1.0), (0.3, 1.0, 0.2, 2.0), (0.7, 0.9, 0.6, 0.5)]:
    exact = action_values(p, q, c_h, c_f, **ep)
    for action, value in exact.items():
      assert simulate(action, p, q, c_h, c_f, rng=rng, n_episodes=200_000, **ep) == pytest.approx(value, abs=0.03)
