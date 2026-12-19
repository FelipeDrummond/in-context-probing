"""Task A scripted check: is there an information gap, and how long does the squeeze strategy take?

Runs scripted policies in the heft-lift env (one attempt each, time limit raised to MAX_S so slow
strategies are timed rather than cut) on a Modal L4:
- fixed grip F (a sweep of forces): close for CLOSE_S, then lift at full speed. The best F per cube
  type is the oracle; the best single F over both types is the best compromise a memoryless policy
  can commit to.
- squeeze: close gently (F_GENTLE), lift PROBE_DZ slowly; if the cube did not follow, squeeze to
  F_FIRM, wait, then lift at full speed. This works for both types without knowing the type; the
  attempt time limit must be shorter than it takes for the multi-attempt task to need memory.
Also records what the policy observes at the squeeze decision point (cube rise, wrist force), the
heft signal. Prints per-type success, time to success and return.

  uv run modal run modal_apps/heft_check.py
"""

import modal

from icp.modal_images import icp_image

app = modal.App("icp-heft-check", image=icp_image)

MAX_S = 6.0
CLOSE_S = 0.15
FORCES = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0)  # N per finger
F_GENTLE, F_FIRM = 1.5, 12.0
PROBE_SPEED = 0.3  # action units (0.15 m/s)
PROBE_DZ = 0.01  # m
FOLLOW_DZ = 0.005  # m: the cube followed if it rose this much
FIRM_WAIT_S = 0.1


@app.function(gpu="L4", timeout=1800)
def check(envs_per_force: int, squeeze_envs: int) -> None:
  from icp.isolate import run_forked

  run_forked(_check, envs_per_force, squeeze_envs)


def _check(envs_per_force: int, squeeze_envs: int) -> None:
  import json

  from isaaclab.app import AppLauncher

  AppLauncher(headless=True).app
  import gymnasium as gym
  import torch
  from isaaclab_tasks.utils import parse_env_cfg

  import icp.tasks  # noqa: F401
  from icp.envs.ball_lift.env_cfg import FINGER_SENSORS, GRIP_FORCE_MAX
  from icp.envs.ball_lift.hidden import FRAGILE
  from icp.envs.ball_lift.mdp import finger_forces
  from icp.envs.heft_lift.env_cfg import GRIP_FORCE_MIN, REST_HEIGHT, SUCCESS_HEIGHT
  from icp.envs.heft_lift.mdp import grip_action

  def g(force: float) -> float:
    return grip_action(force, GRIP_FORCE_MIN, GRIP_FORCE_MAX)

  n_fixed = envs_per_force * len(FORCES)
  n = n_fixed + squeeze_envs
  task = "ICP-HeftLift-Franka-v0"
  cfg = parse_env_cfg(task, device="cuda:0", num_envs=n)
  cfg.episode_length_s = MAX_S
  env = gym.make(task, cfg=cfg)
  u = env.unwrapped
  env.reset(seed=0)
  dev, dt = u.device, u.step_dt
  cube, ee = u.scene["object"], u.scene["ee_frame"]
  hand = u.scene["robot"].find_bodies("panda_hand")[0][0]
  tm = u.termination_manager
  fragile = u.hidden_props[:, FRAGILE] > 0.5  # first attempt's types (resets resample)

  grip = torch.zeros(n, device=dev)
  grip[:n_fixed] = torch.tensor([g(f) for f in FORCES], device=dev).repeat_interleave(envs_per_force)
  squeeze = torch.arange(n, device=dev) >= n_fixed
  grip[squeeze] = g(F_GENTLE)
  phase = torch.zeros(n, dtype=torch.long, device=dev)  # squeeze: 0 close, 1 probe, 2 firm wait, 3 lift
  phase_t = torch.zeros(n, device=dev)
  tcp0 = None
  followed = torch.zeros(n, dtype=torch.bool, device=dev)
  wrist_fz = torch.zeros(n, device=dev)
  rise_at_probe = torch.zeros(n, device=dev)

  done = torch.zeros(n, dtype=torch.bool, device=dev)
  outcome = torch.full((n,), -1, dtype=torch.long, device=dev)  # 0 success, 1 time-out, 2 fell off table, 3 slip
  t_end = torch.zeros(n, device=dev)
  ret = torch.zeros(n, device=dev)
  broke = torch.zeros(n, dtype=torch.bool, device=dev)
  dropped = torch.zeros(n, dtype=torch.bool, device=dev)
  peak = torch.zeros(n, device=dev)
  act = torch.zeros(n, 2, device=dev)
  steps = int(MAX_S / dt) + 2
  for k in range(steps):
    t = k * dt
    tcp_z = ee.data.target_pos_w[:, 0, 2] - u.scene.env_origins[:, 2]
    cube_z = cube.data.root_pos_w[:, 2] - u.scene.env_origins[:, 2]
    if tcp0 is None:
      tcp0 = tcp_z.clone()
    # fixed grip: close, then lift at full speed up to just above the success height
    lift = t >= CLOSE_S
    up = (tcp_z < SUCCESS_HEIGHT + 0.03).float()
    act[:, 0] = up if lift else 0.0
    # squeeze state machine
    p0 = squeeze & (phase == 0) & (t >= CLOSE_S)
    phase[p0], phase_t[p0] = 1, t
    probing = squeeze & (phase == 1)
    reached = probing & (tcp_z - tcp0 >= PROBE_DZ)
    rise_at_probe[reached] = (cube_z - REST_HEIGHT)[reached]
    w = u.scene["robot"].data.body_incoming_joint_wrench_b[:, hand]
    wrist_fz[reached] = w[reached, 2]
    followed[reached] = (cube_z - REST_HEIGHT)[reached] >= FOLLOW_DZ
    to_lift = reached & followed
    to_firm = reached & ~followed
    phase[to_lift] = 3
    phase[to_firm], phase_t[to_firm] = 2, t
    grip[to_firm] = g(F_FIRM)
    firm_done = squeeze & (phase == 2) & (t - phase_t >= FIRM_WAIT_S)
    phase[firm_done] = 3
    act[squeeze, 0] = torch.where(phase[squeeze] == 1, PROBE_SPEED, torch.where(phase[squeeze] == 3, up[squeeze], 0.0))
    act[:, 1] = grip

    _, rew, term, trunc, _ = env.step(act)
    alive = ~done
    ret[alive] += rew[alive]
    f = finger_forces(u, FINGER_SENSORS).amax(dim=-1)
    peak[alive] = torch.maximum(peak[alive], f[alive])
    broke |= alive & u.cube_broken
    dropped |= alive & u.drop_event
    ended = alive & (term | trunc)
    succ = ended & tm.get_term("success")
    off = ended & tm.get_term("object_dropping")
    slipped = ended & tm.get_term("slip")
    outcome[ended] = torch.where(succ[ended], 0, torch.where(off[ended], 2, torch.where(slipped[ended], 3, 1)))
    t_end[ended] = (k + 1) * dt
    done |= ended
    if done.all():
      break
  assert done.all(), "some attempts never ended"

  def summary(mask: torch.Tensor) -> dict:
    m = int(mask.sum())
    if m == 0:
      return {"n": 0}
    s = mask & (outcome == 0)
    return {"n": m, "success": round(s.float().sum().item() / m, 3),
            "t_success_median": round(t_end[s].median().item(), 3) if s.any() else None,
            "t_success_p90": round(t_end[s].quantile(0.9).item(), 3) if s.any() else None,
            "slip": round((mask & (outcome == 3)).float().sum().item() / m, 3),
            "broke": round((mask & broke).float().sum().item() / m, 3),
            "dropped": round((mask & dropped).float().sum().item() / m, 3),
            "return": round(ret[mask].mean().item(), 2), "peak_force": round(peak[mask].mean().item(), 2)}

  res = {"dt": dt, "fixed": {}, "squeeze": {}}
  for i, force in enumerate(FORCES):
    sel = torch.zeros(n, dtype=torch.bool, device=dev)
    sel[i * envs_per_force:(i + 1) * envs_per_force] = True
    res["fixed"][f"{force:g}N"] = {"heavy": summary(sel & ~fragile), "fragile": summary(sel & fragile)}
  res["squeeze"] = {"heavy": summary(squeeze & ~fragile), "fragile": summary(squeeze & fragile),
                    "followed": {"heavy": round(followed[squeeze & ~fragile].float().mean().item(), 3),
                                 "fragile": round(followed[squeeze & fragile].float().mean().item(), 3)}}
  for name, sel in (("heavy", squeeze & ~fragile), ("fragile", squeeze & fragile)):
    res["squeeze"][f"probe_signal_{name}"] = {
      "cube_rise_mm": [round(v * 1000, 1) for v in rise_at_probe[sel].quantile(torch.tensor([0.05, 0.5, 0.95], device=dev)).tolist()],
      "wrist_fz_N": [round(v, 2) for v in wrist_fz[sel].quantile(torch.tensor([0.05, 0.5, 0.95], device=dev)).tolist()],
    }
  print("HEFT " + json.dumps(res), flush=True)


@app.local_entrypoint()
def main(envs_per_force: int = 128, squeeze_envs: int = 512):
  check.remote(envs_per_force, squeeze_envs)
