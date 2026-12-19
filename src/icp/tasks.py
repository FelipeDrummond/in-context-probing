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

gym.register(
  id="ICP-HeftLift-Franka-v0",
  entry_point="isaaclab.envs:ManagerBasedRLEnv",
  disable_env_checker=True,
  kwargs={
    "env_cfg_entry_point": "icp.envs.heft_lift.env_cfg:HeftLiftEnvCfg",
    "rsl_rl_cfg_entry_point": LIFT_PPO,
  },
)

gym.register(
  id="ICP-BoxCarry-Franka-v0",
  entry_point="isaaclab.envs:ManagerBasedRLEnv",
  disable_env_checker=True,
  kwargs={
    "env_cfg_entry_point": "icp.envs.box_carry.env_cfg:BoxCarryEnvCfg",
    "rsl_rl_cfg_entry_point": LIFT_PPO,
  },
)
