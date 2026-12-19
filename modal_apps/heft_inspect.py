"""Task A: what does a trained policy do over an attempt? Grip force and cube height over time, by type.

Runs a checkpoint from /runs/<run> on NUM_ENVS heft-lift attempts, once with the policy mean
(deterministic, as the evaluator) and once sampling its Gaussian (as in training), and prints, per
cube type, the median commanded grip force, cube height, fingertip height, wrist force z every 0.1 s, and success.

  uv run modal run modal_apps/heft_inspect.py --run heft3_H_robust_s0
"""

import modal

from icp.modal_images import icp_image

app = modal.App("icp-heft-inspect", image=icp_image)
vol = modal.Volume.from_name("icp-data")


@app.function(gpu="L4", timeout=1200, volumes={"/data": vol})
def inspect(run: str, num_envs: int, every: int, max_rows: int) -> None:
  from icp.isolate import run_forked

  run_forked(_inspect, run, num_envs, every, max_rows)


def _inspect(run: str, num_envs: int, every: int, max_rows: int) -> None:
  import json

  from isaaclab.app import AppLauncher

  AppLauncher(headless=True).app
  import gymnasium as gym
  import torch
  from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
  from isaaclab_tasks.utils import parse_env_cfg
  from rsl_rl.runners import OnPolicyRunner

  import icp.tasks  # noqa: F401
  from icp.agents import runner_cfg
  from icp.envs.ball_lift.hidden import FRAGILE
  from icp.envs.heft_lift.env_cfg import GRIP_FORCE_MAX, GRIP_FORCE_MIN
  from icp.envs.heft_lift.mdp import grip_force

  params = json.load(open(f"/data/runs/{run}/params.json"))
  variant = params["args"]["variant"]
  attempts, policy_kind = params["args"].get("attempts", 1), params["args"].get("policy", "mlp")
  task = "ICP-HeftLift-Franka-v0"
  cfg = parse_env_cfg(task, device="cuda:0", num_envs=num_envs)
  cfg.seed = 1234
  agent = runner_cfg(variant, 0, 0, policy_kind)
  if attempts > 1:
    cfg.events.hidden_props.params["attempts_per_episode"] = attempts
  env = RslRlVecEnvWrapper(gym.make(task, cfg=cfg), clip_actions=agent.clip_actions)
  if attempts > 1:  # the first attempt only is inspected; the policy needs the two attempt features
    from icp.attempts import MultiAttemptVecEnv
    from icp.envs.heft_lift.env_cfg import SUCCESS_BONUS

    env = MultiAttemptVecEnv(env, reward_scale=1.0 / SUCCESS_BONUS)
  u = env.unwrapped
  runner = OnPolicyRunner(env, agent.to_dict(), log_dir=None, device="cuda:0")
  runner.load(f"/data/runs/{run}/model_final.pt")
  out = {}
  torch.inference_mode().__enter__()  # one mode for both passes: env tensors become inference tensors
  for mode in ("mean", "sampled"):
    env.reset()
    obs = env.get_observations()
    fragile = u.hidden_props[:, FRAGILE] > 0.5
    act_fn = runner.get_inference_policy(device="cuda:0") if mode == "mean" else runner.alg.policy.act
    done = torch.zeros(num_envs, dtype=torch.bool, device="cuda:0")
    succ = torch.zeros_like(done)
    rows = []
    for k in range(int(u.max_episode_length)):
      a = act_fn(obs)
      obs, _, dones, ex = env.step(a)
      runner.alg.policy.reset(dones)
      if attempts > 1:
        dones = ex["attempt_end"]  # stop at the first attempt's end
      succ |= ~done & u.termination_manager.get_term("success")
      if k % every == every - 1 and k < max_rows * every:
        f = grip_force(a[:, 1:2].clamp(-agent.clip_actions, agent.clip_actions), GRIP_FORCE_MIN, GRIP_FORCE_MAX)[:, 0]
        cz = u.scene["object"].data.root_pos_w[:, 2] - u.scene.env_origins[:, 2]
        tz = u.scene["ee_frame"].data.target_pos_w[:, 0, 2] - u.scene.env_origins[:, 2]
        ff = obs["policy"][:, 6:8].max(dim=1).values * GRIP_FORCE_MAX  # measured finger force, N (max of two)
        wz = obs["policy"][:, 10] * 10  # wrist force z in N (policy obs: 1 + 3 + 2 + 2, then force xyz)
        row = {"t": round((k + 1) * u.step_dt, 2)}
        for name, m in (("H", ~fragile & ~done), ("F", fragile & ~done)):
          if m.any():
            row[name] = [round(f[m].median().item(), 2), round(cz[m].median().item() * 1000, 1),
                         round(tz[m].median().item() * 1000, 1), round(wz[m].median().item(), 2),
                         round(ff[m].median().item(), 2), round(ff[m].max().item(), 2), int(m.sum())]
        rows.append(row)
      done |= dones.bool()
    out[mode] = {"rows": rows, "success_heavy": round(succ[~fragile].float().mean().item(), 3),
                 "success_fragile": round(succ[fragile].float().mean().item(), 3)}
  print("INSPECT " + json.dumps(out), flush=True)


@app.local_entrypoint()
def main(run: str, num_envs: int = 512, every: int = 5, max_rows: int = 40):
  inspect.remote(run, num_envs, every, max_rows)
