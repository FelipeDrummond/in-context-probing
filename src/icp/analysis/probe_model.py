"""Analytical probe-or-commit model for Stage B (heavy vs fragile ball), see docs/probe_model.md.

Units: success reward 1, failure (slip or break) reward -fail_cost, heft reward -heft_cost, where
heft_cost = per-step penalty x heft duration in steps. Each attempt: optionally one heft (signal
correct with probability q), then one commit (weak or strong). A commit's outcome reveals the type,
and every later attempt is the same ball, so only the first attempt's decision is uncertain.
Values are exact (closed form); `simulate` is a Monte Carlo cross-check.
"""

import numpy as np

COMMITS = ("commit_weak", "commit_strong")
ACTIONS = (*COMMITS, "heft")


def _continuation(attempts_left: int, success: bool, stop_on_success: bool) -> float:
  """Return of the remaining attempts once the type is known (every later commit succeeds)."""
  if not stop_on_success:
    return float(attempts_left)
  return 0.0 if success or attempts_left == 0 else 1.0


def _commit_values(b: float, fail_cost: float, attempts_left: int, stop_on_success: bool) -> dict[str, float]:
  """Expected episode return of committing now, given belief b = P(heavy)."""
  win = 1 + _continuation(attempts_left, True, stop_on_success)
  lose = -fail_cost + _continuation(attempts_left, False, stop_on_success)
  return {"commit_weak": (1 - b) * win + b * lose, "commit_strong": b * win + (1 - b) * lose}


def _heft_branches(p: float, q: float) -> list[tuple[float, float]]:
  """(probability, posterior P(heavy)) for the two heft signals."""
  branches = []
  for like_heavy, like_fragile in [(q, 1 - q), (1 - q, q)]:
    prob = p * like_heavy + (1 - p) * like_fragile
    if prob > 0:
      branches.append((prob, p * like_heavy / prob))
  return branches


def action_values(
  p: float, q: float, heft_cost: float, fail_cost: float, n_attempts: int = 1, stop_on_success: bool = False,
) -> dict[str, float]:
  """Expected episode return of each first-attempt action, followed by optimal play."""
  assert 0 <= p <= 1 and 0.5 <= q <= 1 and heft_cost >= 0 and fail_cost >= 0 and n_attempts >= 1
  left = n_attempts - 1
  values = _commit_values(p, fail_cost, left, stop_on_success)
  values["heft"] = -heft_cost + sum(
    prob * max(_commit_values(b, fail_cost, left, stop_on_success).values()) for prob, b in _heft_branches(p, q)
  )
  return values


def _heft_success(p: float, q: float, fail_cost: float, left: int, stop_on_success: bool) -> float:
  """P(first commit succeeds) after a heft, committing to the higher-value grip per signal."""
  total = 0.0
  for prob, b in _heft_branches(p, q):
    v = _commit_values(b, fail_cost, left, stop_on_success)
    total += prob * (b if v["commit_strong"] > v["commit_weak"] else 1 - b)
  return total


def solve_cell(
  p: float, q: float, heft_cost: float, fail_cost: float, n_attempts: int = 1, stop_on_success: bool = False,
  tie_margin: float = 0.02,
) -> dict:
  """Optimal first action and robust / oracle / optimal returns and first-attempt success rates.

  Ties go to commit (a heft that changes nothing is not worth taking). near_tie flags cells where
  the best heft and best commit values are within tie_margin (reward units).
  """
  values = action_values(p, q, heft_cost, fail_cost, n_attempts, stop_on_success)
  best_commit = max(COMMITS, key=lambda a: values[a])
  action = "heft" if values["heft"] > values[best_commit] + 1e-9 else best_commit  # 1e-9: float ties
  margin = values["heft"] - values[best_commit]

  p_max = max(p, 1 - p)
  robust_attempt = max(_commit_values(p, fail_cost, 0, False).values())
  if stop_on_success:
    robust = p_max - (1 - p_max) * n_attempts * fail_cost  # the wrong fixed grip fails every attempt
    oracle = 1.0
  else:
    robust = n_attempts * robust_attempt
    oracle = float(n_attempts)
  left = n_attempts - 1
  return {
    "p_heavy": p, "q": q, "heft_cost": heft_cost, "fail_cost": fail_cost,
    "n_attempts": n_attempts, "stop_on_success": stop_on_success,
    "action": action, "probe": action == "heft",
    "action_values": values, "heft_minus_commit": margin, "near_tie": abs(margin) < tie_margin,
    "robust": robust, "oracle": oracle, "optimal": values[action],
    "robust_success": p_max, "oracle_success": 1.0,
    "optimal_success": _heft_success(p, q, fail_cost, left, stop_on_success) if action == "heft" else p_max,
  }


def simulate(
  action: str, p: float, q: float, heft_cost: float, fail_cost: float, rng: np.random.Generator,
  n_episodes: int, n_attempts: int = 1, stop_on_success: bool = False,
) -> float:
  """Monte Carlo mean return of a first-attempt action followed by optimal play (cross-check)."""
  heavy = rng.random(n_episodes) < p
  ret = np.zeros(n_episodes)
  if action == "heft":
    ret -= heft_cost
    signal_heavy = np.where(rng.random(n_episodes) < q, heavy, ~heavy)
    strong = np.zeros(n_episodes, dtype=bool)
    for sig, (like_heavy, like_fragile) in [(True, (q, 1 - q)), (False, (1 - q, q))]:
      prob = p * like_heavy + (1 - p) * like_fragile
      if prob > 0:
        v = _commit_values(p * like_heavy / prob, fail_cost, n_attempts - 1, stop_on_success)
        strong[signal_heavy == sig] = v["commit_strong"] > v["commit_weak"]
  else:
    strong = np.full(n_episodes, action == "commit_strong")
  success = strong == heavy
  ret += np.where(success, 1.0, -fail_cost)
  for _ in range(n_attempts - 1):
    active = ~success if stop_on_success else np.ones(n_episodes, dtype=bool)
    ret += np.where(active, 1.0, 0.0)  # type known after the first commit: later commits succeed
    success = success | active
  return float(ret.mean())
