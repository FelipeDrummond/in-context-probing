# Analytical probe-or-commit model (LAT-56)

The reference that Stage B's learned policy is scored against: for each cell of probe cost ×
failure cost (× prior × heft noise), the Bayes-optimal first move and the expected returns of
robust, oracle and optimal play.

- Model: `src/icp/analysis/probe_model.py` (`solve_cell`, `action_values`; numpy only, exact)
- Script: `uv run python scripts/probe_model.py` (about 2 s on CPU) writes
  `docs/figures/probe_model_decision_map.png` and `outputs/probe_model/results.json`
- Tests: `tests/test_probe_model.py`

Every number below is printed by the script or follows from the closed forms it implements.

## Assumptions

1. **Ball types.** Heavy with probability p (slips unless the grip is strong), fragile with
   probability 1 − p (breaks if the grip is strong). Commit-weak succeeds only on fragile,
   commit-strong only on heavy. Thresholds are fixed, so the type is binary and outcomes are
   deterministic given the type and the grip.
2. **Units.** Success reward = 1 per attempt. A failure (slip or break) gives −c_f and ends the
   attempt. A heft gives −c_h, where c_h = per-step penalty × heft duration in steps. The
   per-step penalty during the lift itself is the same for every action and cancels; any time
   difference between a failed and a successful lift is folded into c_f. All costs are in units
   of the success reward.
3. **Heft.** Gentle: it never breaks or drops the ball, and it fits within the per-attempt time
   limit together with one lift. Its signal names the true type with probability q ∈ [0.5, 1]
   (symmetric noise; q = 1 is the fully informative heft, q = 0.5 is uninformative).
4. **At most one heft per attempt** (see below). After a heft the policy commits.
5. **What a failure reveals.** The next attempt is the same ball (a fresh copy with the same
   type). Any commit outcome, success or failure, reveals the type exactly, given the grip used.
   Design default 4 (the policy sees only the previous reward and an attempt flag) is enough for
   this: reward plus its own grip identifies the type.
6. **Horizon.** Two cases. *Single attempt* (G1 setting). *N = 4 attempts, all played*, return
   summed over attempts (the default multi-attempt wrapper; "success against attempt number"
   needs every attempt to run). For contrast the figure also shows a variant where the episode
   ends at the first success (dashed boundary); it is not the default.
7. **Robust** = the best fixed commit under the prior, the same grip every attempt (memoryless).
   **Oracle** = knows the type, commits correctly, never hefts. **Optimal** = Bayes-optimal,
   may heft.
8. **Ties** go to commit (a heft that changes nothing is not worth its cost). A cell is a
   **near tie** when the best heft and best commit values differ by less than 0.02. Strong vs
   weak is exactly tied at p = 0.5 by symmetry and is not part of the scored decision.

### Repeated hefts under noise: not allowed

One heft per attempt, so in practice one heft per episode (after the first commit the type is
known). Reasons: the per-attempt time limit is sized for one heft and one lift; and repeated
hefts only help if their noise is independent, which the simulator will not obviously provide
(noise that comes from the ball, such as its friction, repeats on every heft). Allowing i.i.d.
repeats would make a noisy heft behave like a near-perfect one at a few times the cost and
overstate the value of probing. If the environment ends up allowing several hefts, this choice
needs revisiting.

## Closed form

Let p_max = max(p, 1 − p) and let P_c be the probability that the first commit after a heft is
right, P_c = Σ_signals max(P(signal, heavy), P(signal, fragile)), which is q when the signal
flips the decision and p_max when it does not. Then

| | value of best commit | value of heft then commit | probe iff |
|---|---|---|---|
| single attempt | p_max − (1 − p_max) c_f | P_c − (1 − P_c) c_f − c_h | c_h < (P_c − p_max)(1 + c_f) |
| N attempts, all played | above + (N − 1) | above + (N − 1) | same as single attempt |
| N ≥ 2, ends at first success | 1 − (1 − p_max) c_f | 1 − (1 − P_c) c_f − c_h | c_h < (P_c − p_max) c_f |

With a perfect heft the single-attempt threshold is the expected guess loss,
(1 − p_max)(1 + c_f), which equals oracle minus robust.

**Finding: with all N attempts played, the decision map is the same as for a single attempt.**
A failure costs the same 1 + c_f in either case, and attempts 2 to N succeed whatever the first
move was, so "commit, fail, learn" saves nothing over a single attempt. "Commit, fail, learn"
competes with probing only if a failure is cheaper with retries, which happens when the episode
ends at the first success: then a failed first attempt costs only c_f (the success is merely
delayed), the probe region shrinks (dashed line), and at c_f = 0 probing never pays.

The limiting cases are unit tests: c_h = 0 with q = 1 always probes; c_h above the expected
guess loss never probes; p ∈ {0, 1} and q = 0.5 never probe; robust ≤ optimal ≤ oracle in every
case. A Monte Carlo check (200k episodes per action) matches the exact values within 0.03.

## Decision map

![decision map](figures/probe_model_decision_map.png)

Blue: probe. Grey: commit blind. Solid line: boundary for single attempt and for N = 4 with all
attempts played. Dashed line: N = 4 ending at first success. Dark band: near tie (< 0.02).
Dots: recommended grid. At p = 0.9 probing is rarely worth it, and with q = 0.8 never: the noisy
signal cannot overturn a 0.9 prior (P_c = p_max), so the heft has no value at any cost.

## Oracle-minus-robust gap and G1

Single attempt (G1 setting), success rate: oracle 1, robust p_max, so the gap is 1 − p_max,
independent of costs (robust picks the more likely type's grip whatever c_f is):

| p(heavy) | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---|---|---|---|---|
| gap (points) | 50 | 40 | 30 | 20 | 10 |

For G1 (≥ 20 points) the prior must lie strictly inside (0.2, 0.8); p = 0.8 sits exactly on the
threshold. At p = 0.5 there are 30 points of headroom. This is an upper bound on what a
simulated G1 can show: a learned oracle below 100%, or a "robust" policy that reacts within an
attempt (feels a slip and regrips harder, which is an implicit heft), both shrink the measured
gap. A measured gap near 50 points at p = 0.5 says the environment matches the model; a gap
well below it points to one of those two effects, worth checking before widening ranges.

With N = 4 attempts all played, the memoryless robust policy stays at p_max per attempt, while
the Bayes-optimal policy is right from attempt 2 on. In commit cells at p = 0.5 its mean success
over the 4 attempts is 0.875 (first attempt 0.5); in probe cells with q = 1 it is 1.0. So the
headline's "80% of oracle success" is reachable in every cell, but in commit cells only through
attempts 2 to 4.

## Recommended Stage B grid

Three slices (p, q) ∈ {(0.5, 1.0), (0.5, 0.8), (0.7, 1.0)}, each over
heft cost c_h ∈ {0.1, 0.4, 0.55, 0.7, 0.85, 1.2, 2.0} × failure cost c_f ∈ {0, 0.5, 1, 2}:
28 cells per slice, 84 in total. To convert c_h to the environment: per-step penalty =
c_h / heft duration in steps.

Regions, by |heft value − best commit value| =: Δ: **near tie** Δ < 0.02 (scored separately),
**boundary** 0.02 ≤ Δ < 0.15, **clear** Δ ≥ 0.15. Defaults: N = 4, all attempts played (same
decisions as single attempt).

| slice | clear probe | boundary probe | near tie | boundary commit | clear commit | "always commit" matches | "always probe" matches |
|---|---|---|---|---|---|---|---|
| p = 0.5, q = 1.0 | 14 | 3 | 0 | 2 | 9 | 39% | 61% |
| p = 0.5, q = 0.8 | 8 | 3 | 0 | 3 | 14 | 61% | 39% |
| p = 0.7, q = 1.0 | 8 | 3 | 0 | 3 | 14 | 61% | 39% |
| **total** | **30** | **9** | **0** | **8** | **37** | **54%** | **46%** |

Neither trivial policy gets near the 80% match criterion, so passing it requires real
decisions; 17 of 84 cells are boundary cells. The values avoid exact boundaries, so there are no
near-tie cells. Per-cell decision (P/C clear probe/commit, p/c boundary probe/commit):

p = 0.5, q = 1.0

| c_f \ c_h | 0.1 | 0.4 | 0.55 | 0.7 | 0.85 | 1.2 | 2.0 |
|---|---|---|---|---|---|---|---|
| 0 | P | p | c | C | C | C | C |
| 0.5 | P | P | P | p | c | C | C |
| 1 | P | P | P | P | p | C | C |
| 2 | P | P | P | P | P | P | C |

p = 0.5, q = 0.8 and p = 0.7, q = 1.0 (identical maps)

| c_f \ c_h | 0.1 | 0.4 | 0.55 | 0.7 | 0.85 | 1.2 | 2.0 |
|---|---|---|---|---|---|---|---|
| 0 | P | c | C | C | C | C | C |
| 0.5 | P | p | c | C | C | C | C |
| 1 | P | P | p | c | C | C | C |
| 2 | P | P | P | P | p | C | C |

The last two slices share a boundary, c_h* = 0.3 (1 + c_f), because P_c − p_max = 0.3 in both,
yet they differ in why: a noisy heft at an even prior versus a perfect heft at a skewed prior
(at p = 0.7 robust always grips strong; at p = 0.5 the two grips tie). Matching both is a control that the
policy responds to the value of information, not to one of its ingredients.

Rationale: p = 0.5 gives the largest G1 gap and is the main slice; p = 0.7 (gap 30) tests the
prior while keeping G1 safe; q = 0.8 tests heft noise at a level where probing still pays in
part of the grid. c_f = 0 rows test that the policy probes even when failure is free (single
attempt / all attempts played), and c_h = 2.0 is a clear-commit column in every slice.

If the wrapper ends the episode at the first success, the same grid becomes commit-heavy
(always-commit matches 71%, 82%, 82% per slice, from the script) and would need larger failure
costs; rerun the script with the final semantics before fixing the grid.

## Results JSON

`outputs/probe_model/results.json` holds, per grid cell and for both horizon variants:
parameters (p_heavy, q, heft_cost, fail_cost, n_attempts, stop_on_success), the optimal action,
the value of each action, heft − best commit, the near-tie flag, the region, expected returns of
robust, oracle and optimal, and first-attempt success rates. It also holds the per-slice summary
and the success-gap table. Scoring code can import `solve_cell` for any other cell.
