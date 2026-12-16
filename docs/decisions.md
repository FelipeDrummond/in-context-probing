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
