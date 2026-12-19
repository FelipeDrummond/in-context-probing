"""Task A: solve the arm's start pose once (hand around the cube, gripper straight down), print joint angles.

With joints 1, 3, 5 at 0 the arm moves in the x-z plane and the hand points straight down when
q6 = q2 - q4 (the Franka "ready" pose satisfies this: -0.785 + 2.356 = 1.571). q7 = pi/4 puts the
fingers along the world y axis. Newton's method with finite differences on (q2, q4) brings the
fingertip point (the stock ee_frame target) to TARGET_TCP; joint states are written directly, so the
solve is kinematic. The printed angles go into icp.envs.heft_lift.env_cfg.START_JOINT_POS.

  uv run modal run modal_apps/heft_start_pose.py [--x 0.4 --z 0.25]
"""

import modal

from icp.modal_images import icp_image

app = modal.App("icp-heft-start-pose", image=icp_image)

# (x, z) m in the robot root frame. Task A (default): the resting cube's centre (rest height 0.021).
# Task B: --x 0.4 --z 0.25, the held box's centre.


@app.function(gpu="L4", timeout=900)
def solve(target_x: float, target_z: float) -> None:
  from icp.isolate import run_forked

  run_forked(_solve, target_x, target_z)


def _solve(target_x: float, target_z: float) -> None:
  import math

  TARGET_TCP = (target_x, target_z)

  from isaaclab.app import AppLauncher

  AppLauncher(headless=True).app
  import gymnasium as gym
  import isaaclab_tasks  # noqa: F401
  import torch
  from isaaclab_tasks.utils import parse_env_cfg

  task = "Isaac-Lift-Cube-Franka-IK-Rel-v0"
  cfg = parse_env_cfg(task, device="cuda:0", num_envs=1)
  cfg.events.reset_object_position.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.3, 0.3), "z": (0.0, 0.0)}
  env = gym.make(task, cfg=cfg)
  u = env.unwrapped
  env.reset(seed=0)
  robot, ee = u.scene["robot"], u.scene["ee_frame"]
  hand = robot.find_bodies("panda_hand")[0][0]

  def q_of(q2: float, q4: float) -> torch.Tensor:
    return torch.tensor([[0.0, q2, 0.0, q4, 0.0, q2 - q4, math.pi / 4, 0.04, 0.04]], device=u.device)

  def tcp(q2: float, q4: float) -> tuple[float, float]:
    q = q_of(q2, q4)
    robot.write_joint_state_to_sim(q, torch.zeros_like(q))
    u.sim.step(render=False)
    u.scene.update(u.physics_dt)
    p = ee.data.target_pos_source[0, 0]
    return p[0].item(), p[2].item()

  q2, q4, h = 0.3, -2.4, 1e-3
  for _ in range(30):
    x, z = tcp(q2, q4)
    e = (TARGET_TCP[0] - x, TARGET_TCP[1] - z)
    if math.hypot(*e) < 2e-4:
      break
    x2, z2 = tcp(q2 + h, q4)
    x4, z4 = tcp(q2, q4 + h)
    j = [[(x2 - x) / h, (x4 - x) / h], [(z2 - z) / h, (z4 - z) / h]]
    det = j[0][0] * j[1][1] - j[0][1] * j[1][0]
    q2 += (j[1][1] * e[0] - j[0][1] * e[1]) / det
    q4 += (-j[1][0] * e[0] + j[0][0] * e[1]) / det
  x, z = tcp(q2, q4)
  res = {"joint_pos": [round(v, 4) for v in q_of(q2, q4)[0].tolist()], "tcp_xz": [round(x, 4), round(z, 4)],
         "tcp_y": round(ee.data.target_pos_source[0, 0, 1].item(), 4),
         "hand_quat_w": [round(v, 4) for v in robot.data.body_quat_w[0, hand].tolist()],
         "limits": robot.data.joint_pos_limits[0, :7].tolist()}
  print("POSE", res, flush=True)


@app.local_entrypoint()
def main(x: float = 0.5, z: float = 0.021):
  solve.remote(x, z)
