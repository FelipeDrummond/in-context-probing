from icp.agents import VARIANT_OBS_GROUPS


def test_oracle_is_robust_plus_privileged_only():
  robust, oracle = VARIANT_OBS_GROUPS["robust"], VARIANT_OBS_GROUPS["oracle"]
  assert set(robust) == set(oracle) == {"policy", "critic"}
  for role in robust:
    assert oracle[role] == robust[role] + ["privileged"]
  assert "privileged" not in sum(robust.values(), [])
