"""Registers the ICP gym tasks. Import inside a running Isaac Sim app (after AppLauncher)."""

import gymnasium as gym

LIFT_PPO = "isaaclab_tasks.manager_based.manipulation.lift.config.franka.agents.rsl_rl_ppo_cfg:LiftCubePPORunnerCfg"

for _stage in ("A", "B"):
  gym.register(
    id=f"ICP-BallLift-Franka-Stage{_stage}-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
      "env_cfg_entry_point": f"icp.envs.ball_lift.env_cfg:BallLiftStage{_stage}EnvCfg",
      "rsl_rl_cfg_entry_point": LIFT_PPO,
    },
  )

for _rung in ("0", "1", "1a", "1b", "2", "3", "2c", "3c"):  # bisection rungs, see icp.envs.ball_lift.bisect_cfg
  gym.register(
    id=f"ICP-Bisect-R{_rung}-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
      "env_cfg_entry_point": f"icp.envs.ball_lift.bisect_cfg:BisectR{_rung}EnvCfg",
      "rsl_rl_cfg_entry_point": LIFT_PPO,
    },
  )
