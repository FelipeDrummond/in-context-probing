"""Train PPO on ball-lift. Runs inside the Isaac image (launched by modal_apps/train.py).

  python -m icp.train --stage A --variant robust --seed 0 --max-iterations 1500 --log-dir /data/runs/x
"""

import argparse
import json
import os
import time


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--stage", choices=["A", "B"], required=True)
  p.add_argument("--variant", choices=["robust", "oracle"], required=True)
  p.add_argument("--seed", type=int, required=True)
  p.add_argument("--max-iterations", type=int, required=True)
  p.add_argument("--num-envs", type=int, default=4096)
  p.add_argument("--log-dir", required=True)
  args = p.parse_args()

  from isaaclab.app import AppLauncher

  AppLauncher(headless=True).app

  import gymnasium as gym
  from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
  from isaaclab_tasks.utils import parse_env_cfg
  from rsl_rl.runners import OnPolicyRunner

  import icp.tasks  # noqa: F401
  from icp.agents import runner_cfg

  task = f"ICP-BallLift-Franka-Stage{args.stage}-v0"
  env_cfg = parse_env_cfg(task, device="cuda:0", num_envs=args.num_envs)
  env_cfg.seed = args.seed
  agent = runner_cfg(args.variant, args.seed, args.max_iterations)
  env = RslRlVecEnvWrapper(gym.make(task, cfg=env_cfg))
  with open(os.path.join(args.log_dir, "params.json"), "w") as f:
    json.dump({"args": vars(args), "task": task, "agent": agent.to_dict()}, f, indent=1, default=str)

  runner = OnPolicyRunner(env, agent.to_dict(), log_dir=args.log_dir, device="cuda:0")
  t0 = time.time()
  runner.learn(num_learning_iterations=agent.max_iterations, init_at_random_ep_len=True)
  runner.save(os.path.join(args.log_dir, "model_final.pt"))
  print(f"TRAIN_DONE wall_s={time.time() - t0:.0f}", flush=True)
  os._exit(0)  # Isaac Sim's shutdown can hang; everything is saved


if __name__ == "__main__":
  main()
