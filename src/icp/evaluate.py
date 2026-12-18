"""Evaluate a ball-lift checkpoint. Runs inside the Isaac image (launched by modal_apps/evaluate.py).

One episode per env. Hidden properties are sampled at the first reset, before any action, from
--prop-seed, so every policy and seed sees the same balls. Actions are deterministic (policy mean).
Writes per-episode outcome (the termination that ended it), slip and break events, return and hidden
properties to --out (JSON). Slips and breaks do not end an episode (see mdp.ball_outcomes).

  python -m icp.evaluate --checkpoint model_final.pt --stage B --variant oracle --out eval.json
"""

import argparse
import hashlib
import json
import os

# First matching termination wins: time-out last.
OUTCOMES = ("object_dropping", "success", "time_out")
HEFT_OUTCOMES = ("slip", "object_dropping", "success", "time_out")


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--checkpoint", required=True)
  p.add_argument("--stage", choices=["A", "B", "H"], required=True)
  p.add_argument("--variant", choices=["robust", "oracle"], required=True)
  p.add_argument("--num-episodes", type=int, default=4096)
  p.add_argument("--prop-seed", type=int, default=1234)
  p.add_argument("--out", required=True)
  p.add_argument("--grip-max", type=float, default=None, help="as in training")
  args = p.parse_args()

  from isaaclab.app import AppLauncher

  AppLauncher(headless=True).app

  import gymnasium as gym
  import torch
  from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
  from isaaclab_tasks.utils import parse_env_cfg
  from rsl_rl.runners import OnPolicyRunner

  import icp.tasks  # noqa: F401
  from icp.agents import runner_cfg

  heft = args.stage == "H"
  task = "ICP-HeftLift-Franka-v0" if heft else f"ICP-BallLift-Franka-Stage{args.stage}-v0"
  env_cfg = parse_env_cfg(task, device="cuda:0", num_envs=args.num_episodes)
  env_cfg.seed = args.prop_seed
  if not heft:
    env_cfg.curriculum.failure_ramp = None  # evaluate at the full failure cost and break force
  if args.grip_max is not None:
    env_cfg.actions.gripper_action.scale = -args.grip_max
  agent = runner_cfg(args.variant, 0, 0)
  # Same action clipping as in training.
  env = RslRlVecEnvWrapper(gym.make(task, cfg=env_cfg), clip_actions=agent.clip_actions)  # resets: properties sampled here
  u = env.unwrapped
  props = u.hidden_props.clone()
  runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device="cuda:0")
  runner.load(args.checkpoint)
  policy = runner.get_inference_policy(device="cuda:0")

  tm = u.termination_manager
  outcomes = HEFT_OUTCOMES if heft else OUTCOMES
  for name in outcomes:
    assert name in tm.active_terms, f"termination {name} missing from {tm.active_terms}"
  n = args.num_episodes
  outcome = torch.full((n,), -1, dtype=torch.long, device="cuda:0")
  ret = torch.zeros(n, device="cuda:0")
  length = torch.zeros(n, dtype=torch.long, device="cuda:0")
  slips = torch.zeros(n, dtype=torch.long, device="cuda:0")
  broke = torch.zeros(n, dtype=torch.bool, device="cuda:0")
  obs = env.get_observations()
  with torch.inference_mode():
    for _ in range(int(u.max_episode_length) + 2):
      obs, rew, dones, _ = env.step(policy(obs))
      alive = outcome < 0
      ret[alive] += rew[alive]
      length[alive] += 1
      # events of the step that ends an episode count; heft-lift: drops count as slips
      slips[alive] += (u.drop_event if heft else u.slip_event)[alive].long()
      broke[alive] |= (u.cube_broken if heft else u.ball_break_event)[alive]
      for k, name in enumerate(outcomes):
        hit = (outcome < 0) & alive & tm.get_term(name)
        outcome[hit] = k
      if (outcome >= 0).all():
        break
  assert (outcome >= 0).all(), "some episodes never ended"

  names = [outcomes[k] for k in outcome.tolist()]
  res = {
    "checkpoint": args.checkpoint, "stage": args.stage, "variant": args.variant, "prop_seed": args.prop_seed,
    "props_sha1": hashlib.sha1(props.cpu().numpy().tobytes()).hexdigest(),
    "rates": {name: names.count(name) / n for name in outcomes}
    | {"any_slip": (slips > 0).float().mean().item(), "broke": broke.float().mean().item(),
       "slips_per_episode": slips.float().mean().item()},
    "episodes": {
      "outcome": names, "slips": slips.tolist(), "broke": broke.tolist(), "return": ret.tolist(),
      "length": length.tolist(),
      "mass": props[:, 0].tolist(), "friction": props[:, 1].tolist(), "fragile": props[:, 2].tolist(),
    },
  }
  with open(args.out, "w") as f:
    json.dump(res, f)
  print("EVAL", json.dumps({k: res[k] for k in ("stage", "variant", "props_sha1", "rates")}), flush=True)
  os._exit(0)


if __name__ == "__main__":
  main()
