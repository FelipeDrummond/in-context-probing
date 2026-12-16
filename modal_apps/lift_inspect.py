"""LAT-59 step 0: inspect Isaac Lab 2.3.2's stock Franka lift task on a Modal L4.

Lists the registered lift tasks, prints the Franka lift env config pieces we will change
(gripper action, object, observations, terminations, finger actuators) and the source of
the config modules, then steps random actions for a raw env-steps/s figure.

  uv run modal run modal_apps/lift_inspect.py
"""

import modal

from icp.modal_images import icp_image

app = modal.App("icp-lift-inspect", image=icp_image)


@app.function(gpu="L4", timeout=1800)
def inspect(task: str, num_envs: int, steps: int) -> dict:
  import time

  t_start = time.perf_counter()
  from isaaclab.app import AppLauncher

  app_launcher = AppLauncher(headless=True)
  app_launcher.app
  t_app = time.perf_counter() - t_start

  import importlib
  import inspect as pyinspect

  import gymnasium as gym
  import torch

  import isaaclab_tasks  # noqa: F401
  from isaaclab_tasks.utils import parse_env_cfg

  lift_ids = sorted(k for k in gym.registry if "Lift" in k)
  print("LIFT TASKS", lift_ids, flush=True)
  spec = gym.registry[task]
  print("SPEC", spec.entry_point, spec.kwargs, flush=True)

  cfg_entry = spec.kwargs["env_cfg_entry_point"]
  mod_name = cfg_entry.split(":")[0] if isinstance(cfg_entry, str) else cfg_entry.__module__
  mod = importlib.import_module(mod_name)
  lift = "isaaclab_tasks.manager_based.manipulation.lift"
  extra = [f"{lift}.lift_env_cfg", f"{lift}.mdp.observations", f"{lift}.mdp.rewards", f"{lift}.mdp.terminations",
           f"{lift}.config.franka.agents.rsl_rl_ppo_cfg"]
  for m in [mod, *(importlib.import_module(n) for n in extra)]:
    print(f"===== SOURCE {m.__file__}", flush=True)
    print(pyinspect.getsource(m), flush=True)
  print("AGENT ENTRY POINTS", {k: v for k, v in spec.kwargs.items() if "agent" in k}, flush=True)

  env_cfg = parse_env_cfg(task, device="cuda:0", num_envs=num_envs)
  print("ACTIONS", env_cfg.actions, flush=True)
  print("OBJECT", env_cfg.scene.object, flush=True)
  print("ROBOT ACTUATORS", env_cfg.scene.robot.actuators, flush=True)
  print("OBSERVATIONS", env_cfg.observations, flush=True)
  print("TERMINATIONS", env_cfg.terminations, flush=True)
  print("EVENTS", env_cfg.events, flush=True)
  print("SIM", env_cfg.sim.dt, env_cfg.decimation, env_cfg.episode_length_s, flush=True)

  env = gym.make(task, cfg=env_cfg)
  obs, _ = env.reset(seed=0)
  print("OBS SHAPES", {k: tuple(v.shape) for k, v in obs.items()}, flush=True)
  print("ACTION SPACE", env.action_space, flush=True)
  act_dim = env.action_space.shape[-1]
  torch.manual_seed(0)
  for _ in range(20):
    env.step(2 * torch.rand(num_envs, act_dim, device="cuda:0") - 1)
  torch.cuda.synchronize()
  t0 = time.perf_counter()
  for _ in range(steps):
    env.step(2 * torch.rand(num_envs, act_dim, device="cuda:0") - 1)
  torch.cuda.synchronize()
  wall = time.perf_counter() - t0
  out = {"task": task, "num_envs": num_envs, "steps": steps, "kit_startup_s": round(t_app, 1),
         "env_steps_per_s": round(num_envs * steps / wall), "gpu": torch.cuda.get_device_name(0)}
  print("RESULT", out, flush=True)
  env.close()
  return out


@app.local_entrypoint()
def main(task: str = "Isaac-Lift-Cube-Franka-v0", num_envs: int = 4096, steps: int = 200):
  print(inspect.remote(task, num_envs, steps))
