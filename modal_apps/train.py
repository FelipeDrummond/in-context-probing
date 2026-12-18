"""Detached PPO training on ball-lift (LAT-62), one run per L4 container.

Each run writes to the Modal volume "icp-data" under /runs/<run_name>/ (TensorBoard files,
checkpoints, params.json, train.log), commits every 10 minutes, and refuses to reuse a run name.
Runs are "<stage>:<variant>:<seed>" triples; the run name is <tag>_<stage>_<variant>_s<seed>.

  uv run modal run --detach modal_apps/train.py --tag pilot --runs A:robust:0,A:oracle:0 --max-iterations 1500
  uv run modal volume ls icp-data /runs
"""

import time
from pathlib import Path

import modal

from icp.modal_images import icp_image

app = modal.App("icp-train", image=icp_image)
volume = modal.Volume.from_name("icp-data", create_if_missing=True)


@app.function(gpu="L4", timeout=8 * 3600, volumes={"/data": volume})
def train(run_name: str, stage: str, variant: str, seed: int, max_iterations: int, num_envs: int,
          failure_cost: float | None = None, init_from: str | None = None,
          grip_max: float | None = None, attempts: int = 1, policy: str = "mlp") -> dict:
  import subprocess

  out = Path("/data/runs") / run_name
  assert not out.exists(), f"{out} exists; pick a new run name"
  out.mkdir(parents=True)
  cmd = ["python", "-m", "icp.train", "--stage", stage, "--variant", variant, "--seed", str(seed),
         "--max-iterations", str(max_iterations), "--num-envs", str(num_envs), "--log-dir", str(out)]
  if failure_cost is not None:
    cmd += ["--failure-cost", str(failure_cost)]
  if grip_max is not None:
    cmd += ["--grip-max", str(grip_max)]
  cmd += ["--attempts", str(attempts), "--policy", policy]
  if init_from is not None:
    ckpt = Path("/data/runs") / init_from / "model_final.pt"
    assert ckpt.exists(), f"{ckpt} missing"
    cmd += ["--init-from", str(ckpt)]
  (out / "cmd.txt").write_text(" ".join(cmd) + "\n")
  t0 = time.time()
  with open(out / "train.log", "w") as log:
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
    last_commit = t0
    while proc.poll() is None:
      time.sleep(30)
      if time.time() - last_commit > 600:
        volume.commit()
        last_commit = time.time()
  # Isaac Sim can exit 0 after a Python exception, so success means the final model exists.
  ok = proc.returncode == 0 and (out / "model_final.pt").exists()
  res = {"run_name": run_name, "ok": ok, "returncode": proc.returncode, "wall_s": round(time.time() - t0)}
  (out / "done.txt").write_text(f"{res}\n")
  volume.commit()
  return res


@app.local_entrypoint()
def main(tag: str, runs: str, max_iterations: int = 1500, num_envs: int = 4096, wait: bool = False):
  """Without --detach the app stops when this returns, so use --detach, or --wait for short runs.

  A run is stage:variant:seed, then optional key=value options:
    cf=<cost>    override every failure cost (name gets _cf<cost>)
    init=<run>   start from that run's model_final.pt (name gets _ws)
    gmax=<N>     grip command range in newtons (name gets _g<N>)
    att=<N>      attempts per episode (name gets _att<N>)
    pol=lstm     recurrent policy (name gets _lstm)
  """
  calls = []
  for spec in runs.split(","):
    stage, variant, seed, *rest = spec.split(":")
    opts = dict(o.split("=", 1) for o in rest)
    assert set(opts) <= {"cf", "init", "gmax", "att", "pol"}, f"unknown options in {spec}"
    name = f"{tag}_{stage}_{variant}_s{seed}" + (f"_cf{opts['cf']}" if "cf" in opts else "") + (
      "_ws" if "init" in opts else "") + (f"_g{opts['gmax']}" if "gmax" in opts else "") + (
      f"_att{opts['att']}" if "att" in opts else "") + (f"_{opts['pol']}" if "pol" in opts else "")
    cost = float(opts["cf"]) if "cf" in opts else None
    calls.append(train.spawn(name, stage, variant, int(seed), max_iterations, num_envs, cost, opts.get("init"),
                             float(opts["gmax"]) if "gmax" in opts else None, int(opts.get("att", 1)),
                             opts.get("pol", "mlp")))
    print(f"spawned {name}: {calls[-1].object_id}")
  if wait:
    for c in calls:
      print(c.get())
