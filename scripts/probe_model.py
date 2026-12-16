"""Analytical probe-or-commit model: decision map figure, recommended Stage B grid, results JSON.

Run: uv run python scripts/probe_model.py
Writes docs/figures/probe_model_decision_map.png and outputs/probe_model/results.json.
"""

import json
import logging
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from icp.analysis.probe_model import solve_cell

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[1]

N_ATTEMPTS = 4
TIE_MARGIN = 0.02  # |heft - best commit| below this: near tie, scored separately
BOUNDARY_MARGIN = 0.15  # below this (and not a tie): boundary cell; above: clear probe / clear commit

# Recommended Stage B grid: slices of (p_heavy, q), each heft cost x failure cost.
GRID_SLICES = [(0.5, 1.0), (0.5, 0.8), (0.7, 1.0)]
GRID_HEFT_COSTS = [0.1, 0.4, 0.55, 0.7, 0.85, 1.2, 2.0]
GRID_FAIL_COSTS = [0.0, 0.5, 1.0, 2.0]

# Figure panels.
PANEL_PS = [0.5, 0.7, 0.9]
PANEL_QS = [1.0, 0.8]
HEFT_AXIS = np.linspace(0, 2.2, 221)
FAIL_AXIS = np.linspace(0, 3, 151)


def region(cell: dict) -> str:
  d = cell["heft_minus_commit"]
  if cell["near_tie"]:
    return "near_tie"
  if abs(d) < BOUNDARY_MARGIN:
    return "boundary_probe" if d > 0 else "boundary_commit"
  return "clear_probe" if d > 0 else "clear_commit"


def margin_map(p: float, q: float, stop_on_success: bool) -> np.ndarray:  # shape: (len(FAIL_AXIS), len(HEFT_AXIS))
  return np.array([
    [solve_cell(p, q, c_h, c_f, N_ATTEMPTS, stop_on_success)["heft_minus_commit"] for c_h in HEFT_AXIS]
    for c_f in FAIL_AXIS
  ])


def plot(path: Path) -> None:
  fig, axes = plt.subplots(len(PANEL_QS), len(PANEL_PS), figsize=(12, 7), sharex=True, sharey=True)
  for i, q in enumerate(PANEL_QS):
    for j, p in enumerate(PANEL_PS):
      ax = axes[i, j]
      fixed = margin_map(p, q, False)
      stop = margin_map(p, q, True)
      ax.contourf(HEFT_AXIS, FAIL_AXIS, (fixed > 1e-9).astype(float), levels=[-0.5, 0.5, 1.5],
                  colors=["#e8e8e8", "#9ecae1"])
      ax.contourf(HEFT_AXIS, FAIL_AXIS, np.abs(fixed), levels=[0, TIE_MARGIN], colors=["#636363"], alpha=0.35)
      ax.contour(HEFT_AXIS, FAIL_AXIS, fixed, levels=[0], colors="black", linewidths=1.5)
      ax.contour(HEFT_AXIS, FAIL_AXIS, stop, levels=[0], colors="black", linewidths=1.2, linestyles="--")
      if (p, q) in GRID_SLICES:
        c_h, c_f = np.meshgrid(GRID_HEFT_COSTS, GRID_FAIL_COSTS)
        ax.scatter(c_h, c_f, s=14, c="#08306b", zorder=3, clip_on=False)
      ax.set_title(f"p(heavy) = {p}, heft accuracy q = {q}", fontsize=10)
  fig.supxlabel("heft cost = per-step penalty x heft steps (success reward = 1)", fontsize=10, y=0.11)
  fig.supylabel("failure cost (success reward = 1)", fontsize=10)
  handles = [
    plt.Rectangle((0, 0), 1, 1, color="#9ecae1", label="probe (heft, then commit)"),
    plt.Rectangle((0, 0), 1, 1, color="#e8e8e8", label="commit blind"),
    plt.Rectangle((0, 0), 1, 1, color="#636363", alpha=0.35, label=f"near tie (< {TIE_MARGIN})"),
    plt.Line2D([], [], color="black", label=f"boundary: single attempt = N={N_ATTEMPTS}, all attempts played"),
    plt.Line2D([], [], color="black", ls="--", label=f"boundary: N={N_ATTEMPTS}, episode ends at first success"),
    plt.Line2D([], [], color="#08306b", marker="o", ls="", label="recommended Stage B grid"),
  ]
  fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=9, frameon=False)
  fig.suptitle("Bayes-optimal first-attempt decision: heavy vs fragile ball", fontsize=12)
  fig.tight_layout(rect=(0, 0.12, 1, 0.96))
  path.parent.mkdir(parents=True, exist_ok=True)
  fig.savefig(path, dpi=150)
  plt.close(fig)


def main() -> None:
  logging.basicConfig(level=logging.INFO, format="%(message)s")
  figure = ROOT / "docs/figures/probe_model_decision_map.png"
  plot(figure)
  log.info("wrote %s", figure)

  grid = []
  for stop_on_success in [False, True]:
    for p, q in GRID_SLICES:
      for c_f in GRID_FAIL_COSTS:
        for c_h in GRID_HEFT_COSTS:
          cell = solve_cell(p, q, c_h, c_f, N_ATTEMPTS, stop_on_success, TIE_MARGIN)
          cell["region"] = region(cell)
          grid.append(cell)

  summary = {}
  for stop_on_success in [False, True]:
    for p, q in GRID_SLICES:
      cells = [c for c in grid if c["stop_on_success"] == stop_on_success and (c["p_heavy"], c["q"]) == (p, q)]
      counts = {r: sum(c["region"] == r for c in cells) for r in
                ["clear_probe", "boundary_probe", "near_tie", "boundary_commit", "clear_commit"]}
      scored = [c for c in cells if not c["near_tie"]]
      key = f"p={p},q={q},{'stop_on_success' if stop_on_success else 'all_attempts'}"
      summary[key] = {
        "cells": len(cells), "regions": counts,
        "always_commit_match": sum(not c["probe"] for c in scored) / len(scored),
        "always_probe_match": sum(c["probe"] for c in scored) / len(scored),
      }
      log.info("%s: %s", key, summary[key])

  gap = [{"p_heavy": p, "oracle_minus_robust_success": 1 - max(p, 1 - p)} for p in [0.5, 0.6, 0.7, 0.8, 0.9]]
  for g in gap:
    log.info("single-attempt success gap at p=%.1f: %.2f", g["p_heavy"], g["oracle_minus_robust_success"])

  # Mean returns over the primary slice, all attempts played (per-attempt success reward 1).
  primary = [c for c in grid if not c["stop_on_success"] and (c["p_heavy"], c["q"]) == GRID_SLICES[0]]
  for c in primary:
    log.info("p=%.1f q=%.1f c_h=%.2f c_f=%.1f  %-13s %-15s robust=%.3f optimal=%.3f oracle=%.1f"
             "  optimal success: first attempt %.3f, mean over %d attempts %.3f",
             c["p_heavy"], c["q"], c["heft_cost"], c["fail_cost"], c["action"], c["region"],
             c["robust"], c["optimal"], c["oracle"], c["optimal_success"], N_ATTEMPTS,
             (c["optimal_success"] + N_ATTEMPTS - 1) / N_ATTEMPTS)

  out = ROOT / "outputs/probe_model/results.json"
  out.parent.mkdir(parents=True, exist_ok=True)
  out.write_text(json.dumps({
    "n_attempts": N_ATTEMPTS, "tie_margin": TIE_MARGIN, "boundary_margin": BOUNDARY_MARGIN,
    "grid_slices": GRID_SLICES, "heft_costs": GRID_HEFT_COSTS, "fail_costs": GRID_FAIL_COSTS,
    "summary": summary, "success_gap": gap, "cells": grid,
  }, indent=1))
  log.info("wrote %s (%d cells)", out, len(grid))


if __name__ == "__main__":
  main()
