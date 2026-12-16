"""LAT-60: does the gripper action set grip force? Checked on a Modal L4 with the Stage A env.

The arm starts in the Franka "ready" pose (gripper pointing straight down; the lift task's default
pose tilts it about 45 deg) and holds it. Env i gets a constant grip command g_i spread over [g_min, 1].
  1. Squeeze: the ball is placed at the fingertip centre and an external upward force equal to its
     weight keeps it there while the fingers close; measured finger-ball normal force vs commanded
     force (g * GRIP_FORCE_MAX).
  2. Hold: the ball is released, the grip command is kept, the arm stays still for a third of the
     phase and then moves; a ball counts as held if it stays within 1 cm of where it was squeezed.
     Compared with the friction prediction force >= m * 9.81 / (2 * mu) per finger, using each env's
     hidden mass and friction.

  uv run modal run modal_apps/grip_check.py
"""

import modal

from icp.modal_images import icp_image

app = modal.App("icp-grip-check", image=icp_image)

READY_POSE = {
  "panda_joint1": 0.0, "panda_joint2": -0.785, "panda_joint3": 0.0, "panda_joint4": -2.356,
  "panda_joint5": 0.0, "panda_joint6": 1.571, "panda_joint7": 0.785,
}


@app.function(gpu="L4", timeout=900)
def grip_check(num_envs: int, g_min: float, squeeze_steps: int, hold_steps: int) -> dict:
  from isaaclab.app import AppLauncher

  app_launcher = AppLauncher(headless=True)
  app_launcher.app

  import gymnasium as gym
  import torch
  from isaaclab.utils.math import quat_apply
  from isaaclab_tasks.utils import parse_env_cfg

  import icp.tasks  # noqa: F401
  from icp.envs.ball_lift.env_cfg import GRIP_FORCE_MAX
  from icp.envs.ball_lift.hidden import FRICTION, MASS

  task = "ICP-BallLift-Franka-StageA-v0"
  cfg = parse_env_cfg(task, device="cuda:0", num_envs=num_envs)
  cfg.scene.robot.init_state.joint_pos.update(READY_POSE)  # zero arm action holds the default pose
  env = gym.make(task, cfg=cfg)
  u = env.unwrapped
  obs, _ = env.reset(seed=0)
  ball, ee, robot = u.scene["object"], u.scene["ee_frame"], u.scene["robot"]
  sensors = [u.scene["left_finger_contact"], u.scene["right_finger_contact"]]
  finger_ids = robot.find_joints("panda_finger_joint.*")[0]
  lf = robot.find_bodies("panda_leftfinger")[0][0]
  finger_axis_w = quat_apply(robot.data.body_quat_w[:1, lf], torch.tensor([[0.0, 0, 1]], device="cuda:0"))[0]

  g = torch.linspace(g_min, 1.0, num_envs, device="cuda:0")
  act = torch.zeros(num_envs, env.action_space.shape[-1], device="cuda:0")
  act[:, -1] = g
  ids = torch.arange(num_envs, device="cuda:0")
  quat = torch.tensor([1.0, 0, 0, 0], device="cuda:0").repeat(num_envs, 1)
  h = u.hidden_props

  # 1. squeeze a weightless ball
  ball.write_root_pose_to_sim(torch.cat([ee.data.target_pos_w[:, 0], quat], dim=-1), ids)
  ball.write_root_velocity_to_sim(torch.zeros(num_envs, 6, device="cuda:0"), ids)
  lift = torch.zeros(num_envs, 1, 3, device="cuda:0")
  lift[:, 0, 2] = h[:, MASS] * 9.81
  ball.set_external_force_and_torque(lift, torch.zeros_like(lift), is_global=True)
  forces = []
  for _ in range(squeeze_steps):
    obs, *_ = env.step(act)
    forces.append(torch.stack([s.data.force_matrix_w[:, 0, 0].norm(dim=-1) for s in sensors], dim=-1))  # (N, 2)
  f = torch.stack(forces[-20:])  # last 20 steps, (20, N, 2)
  f_mean = f.mean(dim=(0, 2))
  chatter = (f.std(dim=0) / f.mean(dim=0).clamp_min(1e-6)).mean(dim=-1)  # per env, relative std over time
  fvec = torch.stack([s.data.force_matrix_w[:, 0, 0] for s in sensors], dim=1)  # (N, 2, 3), world frame
  tilt = fvec[..., 2] / fvec.norm(dim=-1).clamp_min(1e-6)  # vertical share of each finger's normal force
  commanded = g * GRIP_FORCE_MAX
  finger_pos = robot.data.joint_pos[:, finger_ids]
  centred = (finger_pos[:, 0] - finger_pos[:, 1]).abs() < 0.005
  obs_force = obs["policy"][:, -2:] * GRIP_FORCE_MAX
  rel = ball.data.root_pos_w - ee.data.target_pos_w[:, 0]

  # 2. release and hold, still then moving
  ball.set_external_force_and_torque(torch.zeros_like(lift), torch.zeros_like(lift), is_global=True)
  still = hold_steps // 3
  for k in range(hold_steps):
    act[:, 1] = -0.6 if k >= still else 0.0  # step joint 2 after the still third
    obs, _, term, trunc, _ = env.step(act)
    if k == still - 1:
      held_still = (ball.data.root_pos_w - ee.data.target_pos_w[:, 0] - rel).norm(dim=-1) < 0.01
  drift = (ball.data.root_pos_w - ee.data.target_pos_w[:, 0] - rel).norm(dim=-1)
  held = drift < 0.01
  need = h[:, MASS] * 9.81 / (2 * h[:, FRICTION])
  margin = f_mean / need
  edges = [0.0, 0.5, 0.8, 1.0, 1.25, 2.0, float("inf")]
  by_margin = {
    f"{a}-{b}": (int(m.sum()), round(held[m].float().mean().item(), 3) if m.any() else None)
    for a, b in zip(edges[:-1], edges[1:]) for m in [(margin >= a) & (margin < b)]
  }

  order = torch.argsort(g)
  meas, cmd = f_mean[order], commanded[order]
  table = [
    {"cmd_N": round(commanded[i].item(), 2), "meas_N": round(f_mean[i].item(), 2), "chatter": round(chatter[i].item(), 4),
     "finger_pos": [round(x, 4) for x in finger_pos[i].tolist()], "mass": round(h[i, MASS].item(), 3),
     "mu": round(h[i, FRICTION].item(), 3), "need_N": round(need[i].item(), 2), "held_still": bool(held_still[i]),
     "held": bool(held[i]), "drift_m": round(drift[i].item(), 4)}
    for i in order[:: max(1, num_envs // 16)].tolist()
  ]
  r = {
    "finger_axis_w": [round(x, 3) for x in finger_axis_w.tolist()],  # base -> tip; (0, 0, -1) = pointing down
    # monotonic over bins of 8 consecutive commands (neighbouring envs differ by ~0.15 N)
    "monotonic_bins": bool((meas.view(-1, 8).mean(1).diff() > 0).all()),
    "bin_means_N": [round(x, 2) for x in meas.view(-1, 8).mean(1).tolist()],
    "corr_cmd_meas": torch.corrcoef(torch.stack([cmd, meas]))[0, 1].item(),
    "ratio_meas_over_cmd_p10_50_90": [
      round(x, 3) for x in (meas / cmd).quantile(torch.tensor([0.1, 0.5, 0.9], device="cuda:0")).tolist()],
    "chatter_median": chatter.median().item(),
    "finger_force_asymmetry_median": ((f.mean(0)[:, 0] - f.mean(0)[:, 1]).abs() / f.mean(0).mean(-1).clamp_min(1e-6)).median().item(),
    "tilt_abs_max": tilt[f_mean > 0.1].abs().max().item(),
    "obs_force_err_max_N": (obs_force.mean(dim=-1) - forces[-1].mean(dim=-1)).abs().max().item(),
    "centred_frac": centred.float().mean().item(),
    "held_still_frac": held_still.float().mean().item(),
    "held_frac": held.float().mean().item(),
    "held_by_force_over_need": by_margin,  # bin -> (envs, held fraction)
    "prediction_agreement": (held == (margin >= 1)).float().mean().item(),
    "any_reset_during_hold": bool((term | trunc).any()),
    "table": table,
  }
  print("GRIP", {k: v for k, v in r.items() if k != "table"}, flush=True)
  return r


@app.local_entrypoint()
def main(num_envs: int = 128, g_min: float = 0.02, squeeze_steps: int = 60, hold_steps: int = 90):
  r = grip_check.remote(num_envs, g_min, squeeze_steps, hold_steps)
  for k, v in r.items():
    if k != "table":
      print(f"{k}: {v}")
  for row in r["table"]:
    print(row)
