"""LAT-59: simulator checks for the ball-lift env on a Modal L4.

Per stage (A, B):
  1. read-back: masses, inertia scale and friction read from PhysX match env.hidden_props;
     the privileged observation equals hidden_props; the policy observation keeps its stock size.
  2. resampling: a second reset draws new hidden properties.
  3. leak: with a fixed object pose and fixed command, policy observations are identical across
     envs (whose hidden properties differ) at reset and after 30 zero-action steps.
  4. ball drift: horizontal displacement of the resting ball after those steps.
Also: finger friction (must be >= ball friction under the "min" combine mode), and, in a separate
container, raw env-steps/s with random actions at 4096 envs.

  uv run modal run modal_apps/ball_lift_check.py
"""

import modal

from icp.modal_images import icp_image

app = modal.App("icp-ball-lift-check", image=icp_image)


def _launch():
  from isaaclab.app import AppLauncher

  app_launcher = AppLauncher(headless=True)
  app_launcher.app

  import icp.tasks  # noqa: F401  registers ICP-* tasks


def _make(task: str, n: int, deterministic: bool):
  import gymnasium as gym
  from isaaclab_tasks.utils import parse_env_cfg

  cfg = parse_env_cfg(task, device="cuda:0", num_envs=n)
  if deterministic:
    r = cfg.commands.object_pose.ranges
    r.pos_x, r.pos_y, r.pos_z = (0.5, 0.5), (0.0, 0.0), (0.3, 0.3)
    cfg.events.reset_object_position.params["pose_range"] = {"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0)}
  return gym.make(task, cfg=cfg)


# One env per container: Isaac Sim cannot create a second env after closing one in the same
# process (it hung), and env.close() is skipped because it can hang too.
@app.function(gpu="L4", timeout=900)
def check_stage(stage: str, num_envs: int) -> dict:
  _launch()
  import torch

  from icp.envs.ball_lift.hidden import FRAGILE, FRICTION, MASS

  env = _make(f"ICP-BallLift-Franka-Stage{stage}-v0", num_envs, deterministic=True)
  u = env.unwrapped
  obs, _ = env.reset(seed=0)
  h = u.hidden_props.clone()
  ball = u.scene["object"]
  view = ball.root_physx_view
  masses = view.get_masses()[:, 0]
  inertia_scale = view.get_inertias()[:, 0] / ball.data.default_inertia[:, 0].cpu()
  mats = view.get_material_properties()
  robot_mats = u.scene["robot"].root_physx_view.get_material_properties()  # (num_envs, num_shapes, 3)
  r = {
    "stage": stage,
    "mass_err": (masses - h[:, MASS].cpu()).abs().max().item(),
    "inertia_scale_err": (inertia_scale - h[:, MASS].cpu() / ball.data.default_mass[:, 0].cpu()).abs().max().item(),
    "friction_err": (mats[:, :, :2] - h[:, FRICTION].cpu()[:, None, None]).abs().max().item(),
    "privileged_err": (obs["privileged"] - h).abs().max().item(),
    "policy_dim": obs["policy"].shape[-1],
    "mass_range": [h[:, MASS].min().item(), h[:, MASS].max().item()],
    "friction_range": [h[:, FRICTION].min().item(), h[:, FRICTION].max().item()],
    "fragile_frac": h[:, FRAGILE].mean().item(),
    "robot_static_friction_values": sorted({round(x, 3) for x in robot_mats[0, :, 0].tolist()}),
    "robot_shapes_at_finger_friction": int((robot_mats[0, :, 0] == 1.5).sum()),
  }
  pol0 = obs["policy"]
  r["leak_reset"] = (pol0 - pol0[0]).abs().max().item()
  zero = torch.zeros(num_envs, env.action_space.shape[-1], device="cuda:0")
  start_xy = (ball.data.root_pos_w[:, :2] - u.scene.env_origins[:, :2]).clone()
  for _ in range(30):
    obs, *_ = env.step(zero)
  r["leak_after_30_steps"] = (obs["policy"] - obs["policy"][0]).abs().max().item()
  drift = (ball.data.root_pos_w[:, :2] - u.scene.env_origins[:, :2]) - start_xy
  r["ball_drift_max_m"] = drift.norm(dim=-1).max().item()
  r["ball_height_mean_m"] = (ball.data.root_pos_w[:, 2] - u.scene.env_origins[:, 2]).mean().item()
  env.reset(seed=1)
  r["resampled_frac_changed"] = (u.hidden_props[:, MASS] != h[:, MASS]).float().mean().item()
  print("STAGE", r, flush=True)
  return r


@app.function(gpu="L4", timeout=900)
def throughput(num_envs: int, steps: int) -> dict:
  _launch()
  import time

  import torch

  env = _make("ICP-BallLift-Franka-StageA-v0", num_envs, deterministic=False)
  env.reset(seed=0)
  act_dim = env.action_space.shape[-1]
  for _ in range(20):
    env.step(2 * torch.rand(num_envs, act_dim, device="cuda:0") - 1)
  torch.cuda.synchronize()
  t0 = time.perf_counter()
  for _ in range(steps):
    env.step(2 * torch.rand(num_envs, act_dim, device="cuda:0") - 1)
  torch.cuda.synchronize()
  r = {"num_envs": num_envs, "random_action_env_steps_per_s": round(num_envs * steps / (time.perf_counter() - t0)),
       "gpu": torch.cuda.get_device_name(0)}
  print("THROUGHPUT", r, flush=True)
  return r


@app.local_entrypoint()
def main(num_envs: int = 64, throughput_envs: int = 4096, steps: int = 200):
  calls = [check_stage.spawn("A", num_envs), check_stage.spawn("B", num_envs), throughput.spawn(throughput_envs, steps)]
  for c in calls:
    print(c.get())
