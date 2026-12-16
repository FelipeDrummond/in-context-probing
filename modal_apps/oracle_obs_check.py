"""LAT-62: the oracle's actor and critic inputs equal the robust inputs plus the true hidden
properties, and nothing else. Builds both rsl_rl runners on one Stage B env and compares the
tensors they feed their networks.

  uv run modal run modal_apps/oracle_obs_check.py
"""

import modal

from icp.modal_images import icp_image

app = modal.App("icp-oracle-obs-check", image=icp_image)


@app.function(gpu="L4", timeout=900)
def check(num_envs: int = 64) -> dict:
  from isaaclab.app import AppLauncher

  AppLauncher(headless=True).app

  import gymnasium as gym
  import torch
  from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
  from isaaclab_tasks.utils import parse_env_cfg
  from rsl_rl.runners import OnPolicyRunner

  import icp.tasks  # noqa: F401
  from icp.agents import runner_cfg

  task = "ICP-BallLift-Franka-StageB-v0"
  env = RslRlVecEnvWrapper(gym.make(task, cfg=parse_env_cfg(task, device="cuda:0", num_envs=num_envs)))
  for _ in range(5):
    obs, *_ = env.step(2 * torch.rand(num_envs, env.num_actions, device="cuda:0") - 1)
  pol = {v: OnPolicyRunner(env, runner_cfg(v, 0, 1).to_dict(), log_dir=None, device="cuda:0").alg.policy
         for v in ("robust", "oracle")}
  hidden = env.unwrapped.hidden_props
  r = {}
  for role in ("actor", "critic"):
    rob = getattr(pol["robust"], f"get_{role}_obs")(obs)
    ora = getattr(pol["oracle"], f"get_{role}_obs")(obs)
    r[f"{role}_dims"] = [rob.shape[-1], ora.shape[-1]]
    r[f"{role}_prefix_err"] = (ora[:, : rob.shape[-1]] - rob).abs().max().item()
    r[f"{role}_suffix_err"] = (ora[:, rob.shape[-1]:] - hidden).abs().max().item()
  assert r["actor_dims"] == [38, 41] and r["critic_dims"] == [38, 41], r
  assert all(v == 0 for k, v in r.items() if k.endswith("_err")), r
  print("ORACLE_OBS", r, flush=True)
  return r


@app.local_entrypoint()
def main():
  print(check.remote())
