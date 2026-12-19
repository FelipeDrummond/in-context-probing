"""Task B scripted check, part 2: does the contents type change how the box must be carried and placed?

Scripted carries (privileged box pose for the script only), one group of envs per (speed, wait):
move the box SHIFT_Y along y at `speed` (action units, 1 = 0.5 m/s), lower it until it rests on the
table at 0.2 (0.1 m/s), wait `wait` s, release, keep the hand still. Records each env's first outcome
(success, tipped, dropped, time-out) and its time, per contents type.

  uv run modal run modal_apps/box_place_check.py
"""

import modal

from icp.modal_images import icp_image

app = modal.App("icp-box-place-check", image=icp_image)

SPEEDS = (0.2, 0.6, 1.0)
WAITS = (0.0, 0.5, 1.0)


@app.function(gpu="L4", timeout=1800)
def check(envs_per_combo: int = 300, grip: float = 0.0, mass: float = 0.0) -> None:
  from icp.isolate import run_forked

  run_forked(_check, envs_per_combo, grip, mass)


def _check(envs_per_combo: int = 300, grip: float = 0.0, mass: float = 0.0) -> None:
  import itertools
  import json

  from isaaclab.app import AppLauncher

  AppLauncher(headless=True).app
  import gymnasium as gym
  import torch
  from isaaclab_tasks.utils import parse_env_cfg

  import icp.tasks  # noqa: F401
  from icp.envs.box_carry.env_cfg import REST_Z, TARGET
  from icp.envs.box_carry.mdp import C_TYPE, TYPE_NAMES

  combos = list(itertools.product(SPEEDS, WAITS))
  n = envs_per_combo * len(combos)
  task = "ICP-BoxCarry-Franka-v0"
  cfg = parse_env_cfg(task, device="cuda:0", num_envs=n)
  cfg.seed = 0
  if grip > 0:  # override the grip force per finger (action and actuator effort limit)
    cfg.actions.gripper_action.grip_force = grip
    cfg.scene.robot.actuators["panda_hand"].effort_limit_sim = grip
  if mass > 0:  # fix the contents mass, so the total weight says nothing about the type
    cfg.events.contents.params["contents_cfg"].mass = (mass, mass)
  print(f"contents mass: {cfg.events.contents.params['contents_cfg'].mass} kg", flush=True)
  print(f"grip force per finger: {cfg.actions.gripper_action.grip_force} N", flush=True)
  env = gym.make(task, cfg=cfg)
  u = env.unwrapped
  env.reset(seed=0)
  dev = u.device
  dt = u.step_dt
  combo = torch.arange(n, device=dev) // envs_per_combo
  speed = torch.tensor([c[0] for c in combos], device=dev)[combo]
  wait = torch.tensor([c[1] for c in combos], device=dev)[combo]
  kind = u.contents[:, C_TYPE].long().clone()
  box = u.scene["object"]
  tm = u.termination_manager
  outcome = torch.full((n,), -1, dtype=torch.long, device=dev)  # 0 success, 1 tipped, 2 dropped, 3 time-out
  t_end = torch.zeros(n, device=dev)
  touched_at = torch.full((n,), -1.0, device=dev)
  hand = u.scene["robot"].find_bodies("panda_hand")[0][0]
  rel0 = None
  slip = torch.zeros(n, device=dev)  # max sinking of the box relative to the hand before release, m
  with torch.inference_mode():
    for k in range(int(u.max_episode_length)):
      t = k * dt
      p = box.data.root_pos_w - u.scene.env_origins
      act = torch.zeros(n, 4, device=dev)
      act[:, 3] = -1.0
      dy = TARGET[1] - p[:, 1]
      moving = dy.abs() > 0.003
      act[:, 1] = torch.where(moving, torch.sign(dy) * torch.minimum(speed, dy.abs() / 0.01 * 0.5), 0.0)
      lowering = ~moving & (p[:, 2] > REST_Z + 0.002) & (touched_at < 0)
      act[:, 2] = torch.where(lowering, -0.2, 0.0)
      newly = ~moving & ~lowering & (touched_at < 0)
      touched_at[newly] = t
      release = (touched_at >= 0) & (t - touched_at >= wait)
      act[:, 3] = torch.where(release, 1.0, -1.0)
      _, _, term, trunc, _ = env.step(act)
      rel = box.data.root_pos_w[:, 2] - u.scene["robot"].data.body_pos_w[:, hand, 2]
      if k == int(0.3 / dt):
        rel0 = rel.clone()  # after the initial settling
      if rel0 is not None:
        held = (outcome < 0) & ~release
        slip = torch.where(held, torch.maximum(slip, rel0 - rel), slip)
      alive = outcome < 0
      for code, name in ((0, "success"), (1, "tipped"), (2, "object_dropping"), (3, "time_out")):
        hit = alive & tm.get_term(name)
        outcome[hit] = code
        t_end[hit] = t + dt
        alive &= ~hit
      if (outcome >= 0).all():
        break
  res = {}
  for ci, (s, w) in enumerate(combos):
    for ti, name in enumerate(TYPE_NAMES):
      m = (combo == ci) & (kind == ti)
      mm = m.sum().clamp_min(1)
      res[f"v{s}_w{w}_{name}"] = {
        "n": int(m.sum()),
        **{o: round(((outcome == code) & m).sum().item() / mm.item(), 3)
           for code, o in enumerate(("success", "tipped", "dropped", "time_out"))},
        "slip_mm_p90": round(slip[m].quantile(0.9).item() * 1000, 1),
        "t_success": round(t_end[m & (outcome == 0)].median().item(), 2) if (m & (outcome == 0)).any() else None,
      }
  print("PLACE " + json.dumps(res), flush=True)


@app.local_entrypoint()
def main(envs_per_combo: int = 300, grip: float = 0.0, mass: float = 0.0):
  check.remote(envs_per_combo, grip, mass)
