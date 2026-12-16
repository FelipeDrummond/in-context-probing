"""PPO config for ball-lift: Isaac Lab's Franka lift rsl_rl config, with one switch for robust vs oracle.

The two variants differ only in observation groups: the oracle's actor and critic also get the
`privileged` group (true mass, friction, fragile), appended after `policy`.
"""

VARIANT_OBS_GROUPS: dict[str, dict[str, list[str]]] = {
  "robust": {"policy": ["policy"], "critic": ["policy"]},
  "oracle": {"policy": ["policy", "privileged"], "critic": ["policy", "privileged"]},
}


def runner_cfg(variant: str, seed: int, max_iterations: int):
  """rsl_rl OnPolicyRunner config (Isaac Lab configclass). Import inside Isaac Sim only."""
  from isaaclab_tasks.manager_based.manipulation.lift.config.franka.agents.rsl_rl_ppo_cfg import LiftCubePPORunnerCfg

  cfg = LiftCubePPORunnerCfg()
  cfg.seed = seed
  cfg.max_iterations = max_iterations
  cfg.experiment_name = "ball_lift"
  cfg.obs_groups = VARIANT_OBS_GROUPS[variant]
  return cfg
