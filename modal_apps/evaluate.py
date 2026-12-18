"""Evaluate trained ball-lift runs on the Modal volume (LAT-62), one container per run.

Reads /runs/<run>/params.json for stage and variant, evaluates the checkpoint on fixed hidden
properties (src/icp/evaluate.py), and writes /runs/<run>/eval_<checkpoint>_p<prop_seed>.json.

  uv run modal run modal_apps/evaluate.py --runs pilot_A_robust_s0,pilot_A_oracle_s0
"""

import json
from pathlib import Path

import modal

from icp.modal_images import icp_image

app = modal.App("icp-evaluate", image=icp_image)
volume = modal.Volume.from_name("icp-data")


@app.function(gpu="L4", timeout=3600, volumes={"/data": volume})
def evaluate(run_name: str, checkpoint: str, num_episodes: int, prop_seed: int) -> dict:
  import subprocess

  run = Path("/data/runs") / run_name
  params = json.loads((run / "params.json").read_text())["args"]
  out = run / f"eval_{Path(checkpoint).stem}_p{prop_seed}.json"
  cmd = ["python", "-m", "icp.evaluate", "--checkpoint", str(run / checkpoint), "--stage", params["stage"],
         "--variant", params["variant"], "--num-episodes", str(num_episodes), "--prop-seed", str(prop_seed),
         "--out", str(out)]
  if params.get("grip_max") is not None:  # runs from before the option have no key
    cmd += ["--grip-max", str(params["grip_max"])]
  cmd += ["--attempts", str(params.get("attempts", 1)), "--policy", params.get("policy", "mlp")]
  proc = subprocess.run(cmd, capture_output=True, text=True)
  if proc.returncode != 0 or not out.exists():
    raise RuntimeError(f"evaluation failed ({proc.returncode}):\n{proc.stdout[-3000:]}\n{proc.stderr[-3000:]}")
  volume.commit()
  res = json.loads(out.read_text())
  return {"run": run_name, **{k: res[k] for k in ("stage", "variant", "props_sha1", "rates")}}


@app.local_entrypoint()
def main(runs: str, checkpoint: str = "model_final.pt", num_episodes: int = 4096, prop_seed: int = 1234):
  calls = [evaluate.spawn(r, checkpoint, num_episodes, prop_seed) for r in runs.split(",")]
  for c in calls:
    print(json.dumps(c.get()))
