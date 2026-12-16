# Decision log

## 2026-12-16: Separate repo; Isaac Lab 2.3.2 + PhysX on Modal

This project starts after the RoTO/SuperMimic project (repo `dodo-contact-wm`), which stays
open. A separate repo keeps the two histories and dependency sets apart. Carried over by copy:
the Isaac Lab Modal image (`src/icp/modal_images.py`, Isaac Sim 5.1 / Isaac Lab 2.3.2,
Python 3.11) and these conventions from that project's log:

- Training throughput is the steady-state rate from TensorBoard wall times, first interval excluded.
- Multi-seed runs go one seed per L4 container, launched in parallel.
- Costs come from `modal billing report`.
- Detached runs write to a Modal volume run directory, commit periodically, and refuse to
  overwrite an existing run.

Skild's Steel solver (Newton) was considered and not adopted: its reported speed-ups are
simulation-only, and gripper effort control and contact-force sensing, which Stage B needs,
are not documented for it.

## 2026-12-16: Ball-lift env with per-env hidden properties (LAT-59)

`src/icp/envs/ball_lift/`, tasks `ICP-BallLift-Franka-Stage{A,B}-v0` (registered by `import icp.tasks`).
Base: Isaac Lab 2.3.2 `Isaac-Lift-Cube-Franka-v0` (`FrankaCubeLiftEnvCfg`), read from the image with
`modal_apps/lift_inspect.py`: joint-position arm action, `BinaryJointPositionAction` gripper (implicit PD,
stiffness 2000, effort limit 200 N; LAT-60 replaces it), 100 Hz physics with decimation 2, 5 s episodes,
policy observation of 36 values (joints, object position, target, last action).

- **Ball:** sphere, radius 0.025 m, one colour for all envs. Angular damping 2.0 stands in for rolling
  resistance, which PhysX lacks. Friction combine mode "min", so the ball's friction sets finger-ball friction.
- **Fingers:** the Franka USD gives them friction 0.5, which under "min" would cap every ball at 0.5. A
  startup event sets the two finger shapes to 1.5.
- **Hidden properties:** a reset event samples `[mass, friction, fragile]` per env (`hidden.py`, pure torch,
  CPU-tested), writes mass, inertia (scaled by mass ratio, as Isaac Lab's own mass randomisation does) and
  friction through the PhysX view, and keeps them in `env.hidden_props`. Stage A: mass U(0.05, 1.0) kg,
  friction U(0.3, 1.2), never fragile. Stage B: heavy 1.0 kg or fragile 0.1 kg with p = 0.5, friction 0.8.
  The fragile flag has no physical effect yet; LAT-61 adds the break threshold.
- **Observations:** `policy` is the stock group, unchanged; `privileged` holds the hidden properties.

Checks on a Modal L4 (`modal_apps/ball_lift_check.py`, 64 envs per stage):

| Check | Stage A | Stage B |
|---|---|---|
| Max error, sampled vs PhysX mass / inertia scale / friction | 6e-8 / 5e-7 / 0 | 0 / 0 / 0 |
| Privileged obs vs samples | 0 | 0 |
| Policy obs spread across envs, fixed pose and command: at reset / after 30 zero-action steps | 0 / 4.4e-6 | 0 / 4.4e-6 |
| Envs with new mass after a second reset | 100% | 34% (binary property; the rest drew the same type) |

The spread of 4.4e-6 after 30 steps is float noise; with different masses and frictions the resting
ball produces the same policy observations. Drift of a resting ball is zero; a ball nudged by the
fingers is not tested yet.

Raw throughput, random actions, 4096 envs: stock cube task 168,609 env-steps/s, ball task 159,297.
PPO training throughput comes with the launcher (LAT-62).

**Isaac Sim limit:** creating a second env in a process after `env.close()` hung for over 9 minutes
(the container ran about 15 minutes before it was stopped). Checks now use one container per env and skip `close()`.
