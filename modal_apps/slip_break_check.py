"""LAT-61: slip and break on a scripted grasp-and-lift, and L4 throughput. Runs on Modal L4s.

Smoke check (one container per stage). The arm starts in the ready pose (gripper pointing down).
Env i gets a constant grip command spread over [g_min, 1] × 20 N per finger.
  1. Grasp: the ball is placed at the fingertip point with its weight cancelled by an external force
     (as if resting on a support) while the fingers close.
  2. Lift: the force is removed and differential IK raises the fingertip point 0.15 m along a cosine
     profile over 0.6 s (peak acceleration about 2 m/s^2), then holds for 0.5 s.
The env's termination terms and its slip and break events decide the outcome; each env's first one is recorded.
Missed slips: envs with no termination whose ball ends more than 2 cm from the fingertip point.

  uv run modal run modal_apps/slip_break_check.py
"""

import modal

from icp.modal_images import icp_image

app = modal.App("icp-slip-break-check", image=icp_image)

FORCE_BINS = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 13.0, 16.0, 20.5]


def _launch():
  from isaaclab.app import AppLauncher

  AppLauncher(headless=True).app


@app.function(gpu="L4", timeout=900)
def smoke(stage: str, num_envs: int, g_min: float) -> dict:
  _launch()
  import math

  import gymnasium as gym
  import torch
  from isaaclab_tasks.utils import parse_env_cfg

  import icp.tasks  # noqa: F401
  from icp.envs.ball_lift.env_cfg import FINGER_SENSORS, FRANKA_READY_POSE, GRIP_FORCE_MAX
  from icp.envs.ball_lift.hidden import FRAGILE, FRICTION, MASS
  from icp.envs.ball_lift.mdp import finger_forces

  task = f"ICP-BallLift-Franka-Stage{stage}-v0"
  cfg = parse_env_cfg(task, device="cuda:0", num_envs=num_envs)
  cfg.scene.robot.init_state.joint_pos.update(FRANKA_READY_POSE)
  # The env's robot has gravity on (stock); its hand sags under the stock gains while a script holds
  # still. The grip physics is the same without it, so the scripted check turns it off.
  cfg.scene.robot.spawn.rigid_props.disable_gravity = True
  cfg.episode_length_s = 20.0  # the script, not the time limit, ends the run
  cfg.terminations.success.params["height"] = 100.0  # the ball starts in the air here; test slip/break only
  env = gym.make(task, cfg=cfg)
  u = env.unwrapped
  env.reset(seed=0)
  dev = u.device
  ball, ee, robot = u.scene["object"], u.scene["ee_frame"], u.scene["robot"]
  tm = u.termination_manager
  terms = [*tm.active_terms, "slip", "ball_break"]  # slips and breaks are events, not terminations
  arm_ids = robot.find_joints("panda_joint.*")[0]
  hand = robot.find_bodies("panda_hand")[0][0]
  jac_idx = hand - 1  # fixed base: the Jacobian has no row for the root body
  h = u.hidden_props.clone()  # resets after a termination resample it; keep the values of the run
  dt = u.step_dt

  # Resting height of the object's centre above the env origin (the slip and lift thresholds use it).
  for _ in range(25):
    env.step(torch.zeros(num_envs, env.action_space.shape[-1], device=dev))
  rest_height = (ball.data.root_pos_w[:, 2] - u.scene.env_origins[:, 2]).median().item()

  g = torch.linspace(g_min, 1.0, num_envs, device=dev)
  act = torch.zeros(num_envs, env.action_space.shape[-1], device=dev)
  act[:, -1] = g
  ids = torch.arange(num_envs, device=dev)
  quat = torch.tensor([1.0, 0, 0, 0], device=dev).repeat(num_envs, 1)
  first_term = torch.full((num_envs,), -1, dtype=torch.long, device=dev)  # index into terms
  first_step = torch.full((num_envs,), -1, dtype=torch.long, device=dev)
  peak = torch.zeros(num_envs, device=dev)
  step = 0

  def record():
    nonlocal step
    f = finger_forces(u, FINGER_SENSORS).amax(dim=-1)
    alive = first_term < 0
    peak[alive] = torch.maximum(peak[alive], f[alive])
    for k, name in enumerate(terms):
      fired = getattr(u, f"{name}_event") if name in ("slip", "ball_break") else tm.get_term(name)
      hit = alive & fired
      first_term[hit] = k
      first_step[hit] = step
      alive = alive & ~hit
    step += 1

  # 1. grasp
  squeeze_steps, lift_steps, hold_steps = 30, round(0.6 / dt), round(0.5 / dt)
  ball.write_root_pose_to_sim(torch.cat([ee.data.target_pos_w[:, 0], quat], dim=-1), ids)
  ball.write_root_velocity_to_sim(torch.zeros(num_envs, 6, device=dev), ids)
  support = torch.zeros(num_envs, 1, 3, device=dev)
  support[:, 0, 2] = h[:, MASS] * 9.81
  ball.set_external_force_and_torque(support, torch.zeros_like(support), is_global=True)
  for _ in range(squeeze_steps):
    env.step(act)
    record()
  squeeze_force = finger_forces(u, FINGER_SENSORS).mean(dim=-1)

  # 2. lift with differential IK (damped least squares, position only, orientation held by the 6-D solve)
  ball.set_external_force_and_torque(torch.zeros_like(support), torch.zeros_like(support), is_global=True)
  default_q = robot.data.default_joint_pos[:, arm_ids]
  q_target = robot.data.joint_pos[:, arm_ids].clone()
  height = 0.15
  for k in range(lift_steps + hold_steps):
    z0 = height * (1 - math.cos(math.pi * min(k, lift_steps) / lift_steps)) / 2
    z1 = height * (1 - math.cos(math.pi * min(k + 1, lift_steps) / lift_steps)) / 2
    jac = robot.root_physx_view.get_jacobians()[:, jac_idx, :, arm_ids]  # (N, 6, 7), world frame
    dx = torch.zeros(num_envs, 6, device=dev)
    dx[:, 2] = z1 - z0
    lam2 = 0.01**2
    dq = (jac.transpose(1, 2) @ torch.linalg.solve(jac @ jac.transpose(1, 2) + lam2 * torch.eye(6, device=dev), dx[..., None]))[..., 0]
    q_target += dq
    act[:, :7] = (q_target - default_q) / 0.5  # arm action: target = default + 0.5 * action
    env.step(act)
    record()

  rel_end = (ball.data.root_pos_w - ee.data.target_pos_w[:, 0]).norm(dim=-1)
  none = first_term < 0
  missed = none & (rel_end > 0.02)
  cmd = g * GRIP_FORCE_MAX
  bins = list(zip(FORCE_BINS[:-1], FORCE_BINS[1:]))

  def outcome(mask: torch.Tensor) -> dict:
    n = int(mask.sum())
    if n == 0:
      return {"n": 0}
    # held: no termination and the object still within 2 cm of the fingertip point
    out = {"n": n, "held": round((none & ~missed & mask).float().sum().item() / n, 3),
           "missed_slip": round((missed & mask).float().sum().item() / n, 3)}
    for k, name in enumerate(terms):
      out[name] = round(((first_term == k) & mask).float().sum().item() / n, 3)
    return out

  height_end = ball.data.root_pos_w[:, 2] - u.scene.env_origins[:, 2]
  f_end = finger_forces(u, FINGER_SENSORS)
  r = {"stage": stage, "rest_height_m": round(rest_height, 4), "terms": terms, "missed_slips": int(missed.sum()), "num_envs": num_envs,
       "missed_detail": [
         {"cmd_N": round(cmd[i].item(), 2), "mass": round(h[i, MASS].item(), 3), "mu": round(h[i, FRICTION].item(), 3),
          "rel_end_m": round(rel_end[i].item(), 4), "height_end_m": round(height_end[i].item(), 4),
          "finger_force_end_N": [round(x, 2) for x in f_end[i].tolist()]}
         for i in missed.nonzero()[:, 0].tolist()]}
  if stage == "B":
    for name, mask in (("heavy", h[:, FRAGILE] < 0.5), ("fragile", h[:, FRAGILE] > 0.5)):
      r[name] = {f"{a:g}-{b:g}N": outcome(mask & (cmd >= a) & (cmd < b)) for a, b in bins}
    # best single fixed command for both types: max over bins of min(held heavy, held fragile)
    both = [min(r["heavy"][k].get("held", 0), r["fragile"][k].get("held", 0)) for k in r["heavy"]]
    r["best_fixed_command_held_both"] = max(both)
    # contact transient: peak finger force over the commanded force, on fragile balls that did not break
    ok = (h[:, FRAGILE] > 0.5) & (first_term < 0)
    r["fragile_unbroken_peak_over_cmd_max"] = (peak[ok] / cmd[ok]).max().item() if ok.any() else None
  else:
    need = h[:, MASS] * 9.81 / (2 * h[:, FRICTION])
    margin = squeeze_force / need
    edges = [0.0, 0.5, 0.8, 1.0, 1.25, 2.0, float("inf")]
    r["by_force_over_need"] = {f"{a}-{b}": outcome((margin >= a) & (margin < b)) for a, b in zip(edges[:-1], edges[1:])}
    r["by_command"] = {f"{a:g}-{b:g}N": outcome((cmd >= a) & (cmd < b)) for a, b in bins}
  r["first_step_by_term"] = {
    name: torch.bincount(first_step[first_term == k] // 10, minlength=(step + 9) // 10).tolist() for k, name in enumerate(terms)
  }
  print("SMOKE", r, flush=True)
  return r


@app.function(gpu="L4", timeout=900)
def throughput(num_envs: int, steps: int) -> dict:
  _launch()
  import time

  import gymnasium as gym
  import torch
  from isaaclab_tasks.utils import parse_env_cfg

  import icp.tasks  # noqa: F401

  task = "ICP-BallLift-Franka-StageB-v0"
  env = gym.make(task, cfg=parse_env_cfg(task, device="cuda:0", num_envs=num_envs))
  env.reset(seed=0)
  act_dim = env.action_space.shape[-1]
  for _ in range(20):  # first interval excluded
    env.step(2 * torch.rand(num_envs, act_dim, device="cuda:0") - 1)
  torch.cuda.synchronize()
  t0 = time.perf_counter()
  for _ in range(steps):
    env.step(2 * torch.rand(num_envs, act_dim, device="cuda:0") - 1)
  torch.cuda.synchronize()
  r = {"num_envs": num_envs, "random_action_env_steps_per_s": round(num_envs * steps / (time.perf_counter() - t0))}
  print("THROUGHPUT", r, flush=True)
  return r


@app.local_entrypoint()
def main(num_envs: int = 512, g_min: float = 0.02, env_counts: str = "1024,2048,4096", steps: int = 300,
         skip_throughput: bool = False):
  calls = [smoke.spawn(s, num_envs, g_min) for s in ("A", "B")]
  if not skip_throughput:
    calls += [throughput.spawn(int(n), steps) for n in env_counts.split(",")]
  for c in calls:
    print(c.get())
