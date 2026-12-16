"""LAT-55: multi-attempt episodes on the real env (Stage A, N = 4, random actions, Modal L4).

Attempts are shortened to 0.4 s so they end by time-out often. Checks: masses in PhysX equal
env.hidden_props at every step; properties stay fixed across attempt ends inside an episode and
change at episode ends; the learner sees one done per N attempts; observation size and features.
The success path is covered by the CPU tests (random actions do not lift the ball).

  uv run modal run modal_apps/attempts_check.py
"""

import modal

from icp.modal_images import icp_image

app = modal.App("icp-attempts-check", image=icp_image)


@app.function(gpu="L4", timeout=900)
def check(num_envs: int = 256, steps: int = 200, n_attempts: int = 4) -> dict:
  from isaaclab.app import AppLauncher

  AppLauncher(headless=True).app

  import gymnasium as gym
  import torch
  from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
  from isaaclab_tasks.utils import parse_env_cfg

  import icp.tasks  # noqa: F401
  from icp.attempts import MultiAttemptVecEnv
  from icp.envs.ball_lift.env_cfg import SUCCESS_BONUS

  task = "ICP-BallLift-Franka-StageA-v0"
  cfg = parse_env_cfg(task, device="cuda:0", num_envs=num_envs)
  cfg.episode_length_s = 0.4
  cfg.events.hidden_props.params["attempts_per_episode"] = n_attempts
  env = MultiAttemptVecEnv(RslRlVecEnvWrapper(gym.make(task, cfg=cfg)), reward_scale=1 / SUCCESS_BONUS)
  u = env.unwrapped
  view = u.scene["object"].root_physx_view
  obs = env.get_observations()
  r = {"policy_dim": obs["policy"].shape[-1], "mass_mismatch_max": 0.0, "changed_within_episode": 0,
       "unchanged_at_episode_end": 0, "attempt_ends": 0, "episode_ends": 0, "flag_steps": 0}
  ends_per_episode = torch.zeros(num_envs, dtype=torch.long, device="cuda:0")
  bad_episode_lengths = 0
  for _ in range(steps):
    before = u.hidden_props.clone()
    obs, rew, dones, ex = env.step(2 * torch.rand(num_envs, env.num_actions, device="cuda:0") - 1)
    after = u.hidden_props
    d, a = dones.bool(), ex["attempt_end"]
    same = (before == after).all(-1)
    r["changed_within_episode"] += int((~same & ~d).sum())
    r["unchanged_at_episode_end"] += int((same & d).sum())
    r["attempt_ends"] += int(a.sum())
    r["episode_ends"] += int(d.sum())
    r["flag_steps"] += int(obs["policy"][:, -1].sum())
    ends_per_episode += a.long()
    bad_episode_lengths += int((ends_per_episode[d] != n_attempts).sum())  # no success here: always N attempts
    ends_per_episode[d] = 0
    masses = view.get_masses()[:, 0].to("cuda:0")
    r["mass_mismatch_max"] = max(r["mass_mismatch_max"], (masses - after[:, 0]).abs().max().item())
  r["bad_episode_lengths"] = bad_episode_lengths
  r["log_keys"] = sorted(k for k in ex["log"] if k.startswith("Attempt/"))
  assert r["policy_dim"] == 40 and r["changed_within_episode"] == 0 and r["unchanged_at_episode_end"] == 0, r
  assert bad_episode_lengths == 0 and r["episode_ends"] > 0 and r["mass_mismatch_max"] < 1e-5, r
  assert r["flag_steps"] == r["attempt_ends"] - r["episode_ends"], r
  print("ATTEMPTS", r, flush=True)
  return r


@app.local_entrypoint()
def main():
  print(check.remote())
