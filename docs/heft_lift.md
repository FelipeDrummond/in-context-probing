# Task A: heft lift

**Status:** task of record since 2026-12-18 (see `docs/decisions.md`). Code: `src/icp/envs/heft_lift/`,
task `ICP-HeftLift-Franka-v0`, `--stage H` in `icp.train` and `icp.evaluate`.

## Setup

- The Franka's hand starts open around a 4.3 cm cube resting on the table, fingertip point at the
  cube's centre, gripper straight down (`modal_apps/heft_start_pose.py`).
- Two actions: vertical speed of the fingertip point (x, y and orientation held by IK) and grip force
  per finger, log-spaced over 0.5-20 N, always closing.
- Observation (16): fingertip height, cube position relative to the fingertip, finger positions,
  measured finger contact forces, wrist force and torque, last actions. The oracle also gets the
  hidden properties.
- Hidden type, 50/50, identical-looking: **heavy** (1 kg, needs ≥ 10 N per finger) or **fragile**
  (0.1 kg, breaks above 3 N; lifts at 1-2.5 N).
- An attempt ends on success (cube centre above 8 cm, held 0.3 s), slip (cube sinks 3 mm in the
  grasp), cube off the table, or 3 s.

## Rewards (units of the success bonus)

Success +1; potential-based lift shaping, at most 0.5 per attempt; squeeze damage on fragile cubes
above 2 N; drop of a lifted cube −0.5; time −0.05 per second. A slip costs nothing beyond the lost
chance of success, so trying always beats not trying (a 50/50 gamble is worth about +7 per attempt in
raw reward, not trying −1.5).

## Why it forces identification

- The type cannot be seen; it shows only once the hand pulls (cube follows at 1 cm of lift vs stays,
  wrist force −1.2 N vs −2.1 N; `modal_apps/heft_check.py`).
- No single grip works: ≥ 10 N breaks fragile cubes, ≤ 2.5 N lets heavy cubes slip.
- With the slip rule, the probe (a gentle lift) costs the attempt on a heavy cube, so within one
  attempt a policy must commit before it knows. What an attempt revealed pays only in the next.

## Scripted reference (`modal_apps/heft_check.py`, 2026-12-18)

| Policy | Heavy | Fragile |
|---|---|---|
| Fixed grip 1-2.5 N | slip | 100% (~1.0 s) |
| Fixed grip 3-8 N | slip | broken |
| Fixed grip ≥ 10 N | 100% (~1.1 s) | broken |
| Gentle lift, squeeze if the cube stays | slip (3 mm rule) | 100% (1.04 s) |

## Comparisons

- **Single attempt (G1):** oracle vs robust MLP. heft4: 100% vs 50%.
- **Multi-attempt:** episodes of N attempts at the same cube, ending at the first success; success
  per attempt number for robust, oracle and in-context (LSTM). The ideal in-context curve is 50% on
  attempt 1 and 100% on attempt 2.
