"""Train PPO on ball-lift (stages A, B) or heft-lift (H, task A of docs/heft_lift.md). Runs inside the Isaac image (launched by modal_apps/train.py).

  python -m icp.train --stage A --variant robust --seed 0 --max-iterations 1500 --log-dir /data/runs/x
"""

import argparse
import json
import os
import time


def success_bonus(stage: str) -> float:
  if stage == "H":
    from icp.envs.heft_lift.env_cfg import SUCCESS_BONUS
  else:
    from icp.envs.ball_lift.env_cfg import SUCCESS_BONUS
  return SUCCESS_BONUS


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--stage", choices=["A", "B", "H"], required=True)
  p.add_argument("--variant", choices=["robust", "oracle"], required=True)
  p.add_argument("--seed", type=int, required=True)
  p.add_argument("--max-iterations", type=int, required=True)
  p.add_argument("--num-envs", type=int, default=4096)
  p.add_argument("--log-dir", required=True)
  p.add_argument("--failure-cost", type=float, default=None,
                 help="override every failure cost (units of the success bonus)")
  p.add_argument("--grip-max", type=float, default=None,
                 help="grip command range in N (action +-1); the force observation keeps its scale")
  p.add_argument("--init-from", default=None, help="checkpoint to start from (weights only)")
  p.add_argument("--attempts", type=int, default=1,
                 help="attempts per episode at the same hidden properties (icp.attempts); 1 = plain episodes")
  p.add_argument("--policy", choices=["mlp", "lstm"], default="mlp")
  args = p.parse_args()

  from isaaclab.app import AppLauncher

  AppLauncher(headless=True).app

  import gymnasium as gym
  from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
  from isaaclab_tasks.utils import parse_env_cfg
  from rsl_rl.runners import OnPolicyRunner

  import icp.tasks  # noqa: F401
  from icp.agents import runner_cfg
  from icp.attempts import MultiAttemptVecEnv

  task = "ICP-HeftLift-Franka-v0" if args.stage == "H" else f"ICP-BallLift-Franka-Stage{args.stage}-v0"
  env_cfg = parse_env_cfg(task, device="cuda:0", num_envs=args.num_envs)
  env_cfg.seed = args.seed
  if args.failure_cost is not None:
    from icp.envs.ball_lift.env_cfg import SUCCESS_BONUS

    step_dt = env_cfg.sim.dt * env_cfg.decimation
    for term in env_cfg.failure_costs():
      getattr(env_cfg.rewards, f"{term}_outcome").weight = -args.failure_cost * SUCCESS_BONUS / step_dt
  if args.grip_max is not None:
    env_cfg.actions.gripper_action.scale = -args.grip_max  # finger joints close toward 0
  agent = runner_cfg(args.variant, args.seed, args.max_iterations, args.policy)
  from icp.envs.ball_lift.env_cfg import PPO_STEPS_PER_ITER

  assert agent.num_steps_per_env == PPO_STEPS_PER_ITER, "the failure-cost ramp is set in PPO iterations"
  if args.attempts > 1:
    env_cfg.events.hidden_props.params["attempts_per_episode"] = args.attempts
  env = RslRlVecEnvWrapper(gym.make(task, cfg=env_cfg), clip_actions=agent.clip_actions)
  if args.attempts > 1:
    env = MultiAttemptVecEnv(env, reward_scale=1.0 / success_bonus(args.stage))
  with open(os.path.join(args.log_dir, "params.json"), "w") as f:
    json.dump({"args": vars(args), "task": task, "agent": agent.to_dict()}, f, indent=1, default=str)

  runner = OnPolicyRunner(env, agent.to_dict(), log_dir=args.log_dir, device="cuda:0")
  if args.init_from is not None:
    # Weights and noise std; fresh optimizer. Iteration numbers continue from the checkpoint's.
    runner.load(args.init_from, load_optimizer=False)
  t0 = time.time()
  runner.learn(num_learning_iterations=agent.max_iterations, init_at_random_ep_len=True)
  runner.save(os.path.join(args.log_dir, "model_final.pt"))
  print(f"TRAIN_DONE wall_s={time.time() - t0:.0f}", flush=True)
  os._exit(0)  # Isaac Sim's shutdown can hang; everything is saved


if __name__ == "__main__":
  main()
