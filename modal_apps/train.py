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
def train(run_name: str, stage: str, variant: str, seed: int, max_iterations: int, num_envs: int) -> dict:
  import subprocess

  out = Path("/data/runs") / run_name
  assert not out.exists(), f"{out} exists; pick a new run name"
  out.mkdir(parents=True)
  cmd = ["python", "-m", "icp.train", "--stage", stage, "--variant", variant, "--seed", str(seed),
         "--max-iterations", str(max_iterations), "--num-envs", str(num_envs), "--log-dir", str(out)]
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
  res = {"run_name": run_name, "returncode": proc.returncode, "wall_s": round(time.time() - t0)}
  (out / "done.txt").write_text(f"{res}\n")
  volume.commit()
  return res


@app.local_entrypoint()
def main(tag: str, runs: str, max_iterations: int = 1500, num_envs: int = 4096, wait: bool = False):
  """Without --detach the app stops when this returns, so use --detach, or --wait for short runs."""
  calls = []
  for spec in runs.split(","):
    stage, variant, seed = spec.split(":")
    name = f"{tag}_{stage}_{variant}_s{seed}"
    calls.append(train.spawn(name, stage, variant, int(seed), max_iterations, num_envs))
    print(f"spawned {name}: {calls[-1].object_id}")
  if wait:
    for c in calls:
      print(c.get())
