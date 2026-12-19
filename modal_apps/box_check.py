"""Task B scripted check, part 1: does the grasp hold, and do the contents types read differently?

Also: held-out accuracy of a linear classifier predicting the type from the wrist force (y, z) in
each window of WINDOWS (chance about 1/3). Per env (types sampled at reset, NUM_ENVS envs): hold still for HOLD_S, then shake along y (the
contents' axis) with a sine velocity command of SHAKE_AMP at SHAKE_HZ for SHAKE_S, then hold still.
Prints, per type and every 0.04 s: median wrist force y and z (N, hand frame), finger force (N), box slip relative to the
fingertip point (mm, since the first step), median contents joint position (mm), max box tilt (deg), and tipped/dropped counts.

  uv run modal run modal_apps/box_check.py
"""

import modal

from icp.modal_images import icp_image

app = modal.App("icp-box-check", image=icp_image)

HOLD_S, SHAKE_S, AFTER_S = 1.0, 0.4, 1.6
SHAKE_HZ, SHAKE_AMP = 2.5, 1.0  # action units (1 = 0.5 m/s)


WINDOWS = {"rest_before": (0.5, 1.0), "shake_and_after": (1.0, 1.8), "rest_after": (2.5, 3.0)}


def type_accuracy(x, y, n_classes: int = 3, steps: int = 500) -> float:
  """Held-out accuracy of a logistic regression predicting the type from x (features standardised).

  Half the envs train, half test. Chance is about 1/3.
  """
  import torch

  n = x.shape[0]
  perm = torch.randperm(n, generator=torch.Generator().manual_seed(0)).to(x.device)
  tr, te = perm[: n // 2], perm[n // 2:]
  mu, sd = x[tr].mean(0), x[tr].std(0) + 1e-6
  x = (x - mu) / sd
  with torch.inference_mode(False):
    xt, yt = x[tr].clone(), y[tr].clone()
    lin = torch.nn.Linear(x.shape[1], n_classes).to(x.device)
    opt = torch.optim.Adam(lin.parameters(), lr=1e-2, weight_decay=1e-3)
    for _ in range(steps):
      opt.zero_grad()
      torch.nn.functional.cross_entropy(lin(xt), yt).backward()
      opt.step()
    return round((lin(x[te].clone()).argmax(-1) == y[te]).float().mean().item(), 3)


@app.function(gpu="L4", timeout=1200)
def check(num_envs: int = 512) -> None:
  from icp.isolate import run_forked

  run_forked(_check, num_envs)


def _check(num_envs: int = 512) -> None:
  import json
  import math

  from isaaclab.app import AppLauncher

  AppLauncher(headless=True).app
  import gymnasium as gym
  import torch
  from isaaclab_tasks.utils import parse_env_cfg

  import icp.tasks  # noqa: F401
  from icp.envs.box_carry.mdp import C_TYPE, TYPE_NAMES, box_up

  task = "ICP-BoxCarry-Franka-v0"
  cfg = parse_env_cfg(task, device="cuda:0", num_envs=num_envs)
  cfg.seed = 0
  env = gym.make(task, cfg=cfg)
  u = env.unwrapped
  env.reset(seed=0)
  box = u.scene["object"]
  j = box.find_joints("contents_joint")[0]
  kind = u.contents[:, C_TYPE].long()
  dt = u.step_dt
  steps = round((HOLD_S + SHAKE_S + AFTER_S) / dt)
  rel0 = None
  rows = []
  series = []  # wrist force y, z per step: (steps, num_envs, 2)
  with torch.inference_mode():
    for k in range(steps):
      t = (k + 1) * dt
      act = torch.zeros(num_envs, 4, device=u.device)
      act[:, 3] = -1.0  # keep holding
      if HOLD_S <= t < HOLD_S + SHAKE_S:
        act[:, 1] = SHAKE_AMP * math.sin(2 * math.pi * SHAKE_HZ * (t - HOLD_S))
      env.step(act)
      w_all = u.scene["robot"].data.body_incoming_joint_wrench_b[:, u.scene["robot"].find_bodies("panda_hand")[0][0]]
      series.append(w_all[:, 1:3].clone())
      rel = box.data.root_pos_w - u.scene["ee_frame"].data.target_pos_w[:, 0]
      rel0 = rel.clone() if rel0 is None else rel0
      if k % 5 == 4:
        w = u.scene["robot"].data.body_incoming_joint_wrench_b[:, u.scene["robot"].find_bodies("panda_hand")[0][0]]
        ff = torch.stack([u.scene.sensors[f"{sd}_finger_contact"].data.force_matrix_w[:, 0, 0].norm(dim=-1)
                          for sd in ("left", "right")], dim=-1).mean(dim=-1)
        tilt = torch.rad2deg(torch.acos(box_up(u)[:, 2].clamp(-1.0, 1.0)))
        row = {"t": round(t, 2)}
        for i, name in enumerate(TYPE_NAMES):
          m = kind == i
          row[name] = [round(w[m, 1].median().item(), 2), round(w[m, 2].median().item(), 2), round(ff[m].median().item(), 1),
                       round(((rel - rel0)[m].norm(dim=-1)).median().item() * 1000, 1),
                       round(box.data.joint_pos[m, j[0]].median().item() * 1000, 1),
                       round(tilt[m].max().item(), 1)]
        rows.append(row)
  series = torch.stack(series)  # (steps, n, 2)
  acc = {}
  for name, (a, b) in WINDOWS.items():
    x = series[round(a / dt):round(b / dt)].permute(1, 0, 2).reshape(num_envs, -1)  # (n, window * 2)
    acc[name] = type_accuracy(x, kind)
  tipped = {name: int((u.tipped & (kind == i)).sum()) for i, name in enumerate(TYPE_NAMES)}
  box_z = box.data.root_pos_w[:, 2] - u.scene.env_origins[:, 2]
  up = box_up(u)
  out = {"type_accuracy": acc, "box_up_xy_median": [round(up[:, 0].median().item(), 4), round(up[:, 1].median().item(), 4)],
         "rows": rows, "tipped": tipped, "counts": {n: int((kind == i).sum()) for i, n in enumerate(TYPE_NAMES)},
         "box_z_median": round(box_z.median().item(), 4), "box_z_min": round(box_z.min().item(), 4)}
  print("BOXCHECK " + json.dumps(out), flush=True)


@app.local_entrypoint()
def main(num_envs: int = 512):
  check.remote(num_envs)
