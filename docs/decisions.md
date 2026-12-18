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

## 2026-12-16: Grip-force control and finger force sensing (LAT-60)

The stock gripper (binary open/close, stiff position control) is replaced so the policy sets how hard
it squeezes:

- **Action:** one value in [-1, 1] for both fingers (`GripForceAction`); each finger joint gets effort
  `-20 N × action`, so +1 closes with 20 N per finger and -1 opens. One value keeps the two finger forces
  equal. The arm action is unchanged; the action size stays 8 (7 arm + 1 grip).
- **Finger actuator:** stiffness 0, so the command is a force, not a position. Damping 10 N·s/m slows the
  fingers only (closing speed about force / damping). Effort limit 20 N, the action's range.
- **Range:** 20 N per finger. Holding needs about m·9.81 / (2μ) per finger: 16.4 N for 1 kg at μ = 0.3.
- **Sensing:** a contact sensor on each finger, filtered to the ball. The policy observes both normal
  forces divided by 20 N (policy observation 36 → 38 values).
  Separate sensors because one filtered sensor over both fingers needs one filter entry per body.
- **Finger pads:** the Franka USD's finger collision shape is a convex hull of the finger whose inner face
  is 2.5 mm narrower at the tip than at the base. A box pad (18 × 5 × 48 mm) on each finger stands 1 mm
  proud of that face, so the ball touches a flat, parallel face. Added by a spawn function before the
  envs are cloned (`spawn_franka_with_pads`). The finger friction event now covers 4 shapes, all at 1.5.
- **Robot gravity off:** with gravity and the stock arm gains (stiffness 80) the hand sagged about 15 cm
  under a zero action. Isaac Lab's `FRANKA_PANDA_HIGH_PD_CFG` does the same; the real Franka compensates
  gravity. This changes the arm's dynamics against the stock task; the arm action itself is unchanged.

Check on a Modal L4 (`modal_apps/grip_check.py`, 512 envs, commands 0.4–20 N per finger). The arm is in
the Franka "ready" pose, gripper pointing straight down. A ball whose weight is cancelled is squeezed for
0.6 s, then released and held for 1.8 s: still for the first third, then with joint 2 stepped by 0.3 rad.

| Check | Result |
|---|---|
| Measured vs commanded force: correlation; ratio p10 / median / p90 | 0.9995; 0.987 / 0.997 / 1.002 |
| Mean measured force rises over all 64 bins of 8 commands | yes |
| Chatter (relative std over 0.2 s, median) / left-right force difference (median) | 0.02% / 0.5% |
| Policy force observation vs sensor | 2e-6 N |
| Balls held: arm still / after arm motion | 92% / 87% |
| Held vs friction prediction (force ≥ m·9.81 / 2μ) | agrees for 88% of envs |
| Policy observation spread across envs (`ball_lift_check.py`, 30 steps) | 6e-8 |

Held fraction by measured force over predicted need: below 0.5: 8% (40 envs); 0.5–0.8: 59% (37);
0.8–1.0: 100% (21); 1.0–1.25: 90% (20); 1.25–2: 99% (70); above 2: 97% (324). The sim holds a little
more than Coulomb friction predicts: the threshold sits near 0.6–0.8 of m·9.81 / 2μ. Stage B's
force thresholds should use the measured threshold, not the formula. The few drops at high margin
come during the arm step (about 1 cm shifts, at the threshold).

Found along the way:

- **Gripper tilt:** at the lift task's default arm pose the fingers point about 45° from vertical.
  A ball squeezed there drifted across the 21 mm wide fingers and slid off their edge (6–13% held). The
  check therefore uses the ready pose; the env's default pose is unchanged, since the policy sets the
  orientation. The pads alone did not fix it; pointing down did.
- **Sideways drift:** the two fingers are independent joints with equal force, so the fingers and ball
  together can slide sideways until one finger reaches its open limit (62% of envs). Grip force and
  holding are unaffected: that finger's force then comes from its joint limit. The real Franka couples
  its fingers. Revisit only if it hurts lifting.
- **Smallest command:** at 0.4 N the fingers closed past the ball (no contact). Commands below about
  1 N per finger do not catch a ball reliably.


## 2026-12-16: Slip and break, stage configs, smoke check and throughput (LAT-61)

One env episode is one attempt (the multi-attempt wrapper is LAT-55). New termination terms, logged
separately by Isaac Lab as `Episode_Termination/slip` and `Episode_Termination/ball_break`:

- **Slip** (`mdp.ball_slip`): the ball counts as grasped while both fingers press on it with more than
  0.2 N. An attempt ends if a grasped ball moves more than 2 cm relative to the fingertip point (from
  where the grasp began), or if a ball grasped above 6 cm falls back below 4 cm (a drop). Heights are
  ball-centre heights above the env origin; a resting ball sits at 2.2 cm. A ball the fingers never
  grasped cannot slip; missing it just earns no lift reward.
- **Break** (`mdp.ball_break`): a fragile ball breaks when either finger presses on it with more than
  3 N. Only finger-ball force counts, so table impacts never break it. A finger pressing the ball into
  the table does count.
- **Failure costs** (one-off rewards on these terminations, in episode-reward units; holding the ball
  lifted earns 15 per second): Stage A slip 5 (mild); Stage B slip 30 and break 30, a default for G1
  that M3 sweeps. The stock `time_out` and `object_dropping` terms stay.

**Stage configs.** Stage A: mass U(0.05, 1.0) kg, friction U(0.3, 1.2), never fragile, slip cost 5.
Stage B: heavy 1.0 kg or fragile 0.1 kg with p = 0.5, friction 0.8, break force 3 N, slip and break
cost 30. Heavy balls need about 6.1 N per finger by Coulomb friction (about 5 N measured), so the
3 N break force leaves no single grip force that holds a heavy ball and spares a fragile one.

**Smoke check** (`modal_apps/slip_break_check.py`, Modal L4, 512 envs per stage). Ready pose, gripper
pointing down; grip commands 0.4–20 N per finger. The ball is grasped with its weight supported, then
lifted 15 cm by differential IK over 0.6 s (peak acceleration about 2 m/s²) and held 0.5 s. Outcomes come
from the env's own termination terms. Stage B, share of envs per outcome:

| Command per finger | Heavy: held / slip | Fragile: held / slip / break |
|---|---|---|
| 0–1 N | 0 / 100% | 73% / 27% / 0 |
| 1–2 N | 0 / 100% | 100% / 0 / 0 |
| 2–3 N | 0 / 100% | 93% / 0 / 7% |
| 3–4 N | 0 / 100% | 0 / 0 / 100% |
| 4–5 N | 91% / 9% | 0 / 0 / 100% |
| 5–20 N | 100% / 0 | 0 / 0 / 100% |

In every command bin, at least one type fails in every env, so no fixed grip works for both. Breaks happen while squeezing (first 0.2 s),
slips during the lift (0.6–1.2 s). The largest peak force on an unbroken fragile ball was 1.06× its
command, so contact transients do not cause breaks.

Stage A, held fraction by squeeze force over Coulomb need (m·9.81 / 2μ per finger): below 0.5: 13%
(40 envs); 0.5–0.8: 73% (37); 0.8 and above: 100% (435). By command: 19% below 1 N, 31% at 1–2 N,
58% at 2–3 N, 89% at 3–4 N, 100% from 4 N. One env had no termination but lost the ball: at 0.4 N the
fingers closed past it, so it was never grasped (not a slip).

Not checked yet: false slips or breaks during free exploration (for example regrasping a ball on the
table). Watch `Episode_Termination/slip` and `ball_break` in the first G1 runs (LAT-62).

**Throughput**, Stage B, random actions, L4, steady state (first 20 steps excluded, 300 timed):
1024 envs 43,841 env-steps/s; 2048 envs 74,547; 4096 envs 134,495. Down from 159,297 before grip
sensing (LAT-59 entry); the contact sensors and pad shapes cost about 15%.

## 2026-12-16: Multi-attempt episodes (LAT-55)

An *attempt* is one env episode in Isaac Lab's sense: it ends on success, slip, break, drop or
time-out, and the env auto-resets arm and ball. An *episode* is up to N attempts at the same ball and
ends at the first success or after attempt N (proposal default 2). `src/icp/attempts.py`:

- **`AttemptTracker`** (on the env, `env.attempts`): the hidden-property reset event asks it, for the
  envs being reset, whether a new episode starts, and resamples properties only there. Other envs keep
  their ball for the next attempt (a fresh copy after a break: nothing physical persists). N is the
  event parameter `attempts_per_episode`; the default 1 gives plain single-attempt episodes (G1).
- **`MultiAttemptVecEnv`** wraps the rsl_rl vec env. The learner sees `done` only at episode end, so
  recurrent state and returns carry across attempts; a time-out counts as truncation only when it
  ends the episode (attempt N), so mid-episode attempt ends bootstrap through.
- **Observation:** the policy group gets two values: the previous attempt's return divided by the
  success bonus, and an attempt-boundary flag. **The return is held for the whole attempt; the flag
  is 1 only on the first step of attempts 2..N.** Held, because a memoryless or short-context policy
  would otherwise see it for one step only; the one-step flag still marks the boundary exactly.
  Both are 0 in the first attempt. No categorical outcome (agreed): "break" would give the type away.
- **Logging:** `Attempt/success_rate_k` and `Attempt/share_k` in the rsl_rl log, over a recent window
  (counts decay by 0.99 per step); per-step `attempt_end`, `attempt_index` and `attempt_outcome` in
  the step extras for evaluation.
- **Not supported:** calling `env.reset()` mid-run. It would count as an attempt end for every env.

Checks. CPU tests on a fake vectorised env (`tests/test_attempts.py`), with attempts ending at random
times and outcomes so envs sit at different attempt indices:
- properties fixed within an episode and resampled at its end;
- exactly one learner `done` per episode, at the first success or attempt N;
- attempt index, previous-return and flag features correct;
- truncation only at episode end.
Removing the success rule makes one test fail, as it should.

On the real env (`modal_apps/attempts_check.py`, Stage A, N = 4, 256 envs, random actions, 0.4 s
attempts, 200 steps):
- PhysX masses match `hidden_props` within 6e-8 at every step;
- 0 property changes within an episode, and 0 episode ends without a change;
- 2,560 attempt ends produced 512 episode ends, each after exactly 4 attempts;
- the boundary flag fired on exactly the 2,048 mid-episode attempt ends;
- the policy observation is 40 values.
The success path in the real env is covered only by the CPU tests, because random actions never
lift the ball.

## 2026-12-18: Ball and cube Stage B dropped; task A (heft lift) replaces them

Stage B on the stock lift (reach, grasp, lift) never gave a clean robust-vs-oracle comparison:
- **cube2** (oracle, failure cost 0, 1,500 iterations): heavy 34.6% success, 52.9% slip; fragile
  99.6% time-out. Lifting appeared only after ~900 iterations.
- **cube3** (cost 1, failures do not end the episode) and **cube4** (cost ramped from 0 over
  iterations 300-800): never lifted.
- **cube5** (break force and cost ramped together): 28% success at iteration 300, collapsed when the
  ramp began, success 0 at the end (heavy 0.1%, fragile 100% time-out).
Most of the effort went into reaching and grasping, which the research question does not need.
Decision (with Felipe): fragility is one instance, not the goal; the goal is identifying hidden
properties from vision and proprioception in context. Simplify the task so the comparison is cheap.

**Task A** (`src/icp/envs/heft_lift/`, spec in `docs/heft_lift.md`): the hand starts open around the
cube; two actions, vertical speed and grip force. Changes that made it learnable, each found by a
failed run:
- Lift reward potential-based (heft1: 0.1 per second held → both policies kept the gripper open
  by iteration 8).
- Grip action log-spaced over 0.5-20 N (heft2: the fragile 1-2.5 N window was 4% of a linear
  ±20 N range; the oracle lifted heavy cubes only, 50.6% success).
- A slip (cube sinks 3 mm in the grasp) ends the attempt, no cost. Without it the robust MLP
  learned to probe within the attempt (gentle lift, loosen when the cube follows) and the task
  needed no memory across attempts; the scripted squeeze strategy solved both types (heavy 1.32 s,
  fragile 1.04 s).

Results, 300 iterations, one seed, deterministic evaluation on 4,096 fixed cubes:

| Run | Heavy | Fragile |
|---|---|---|
| heft3 oracle (no slip rule) | 100% (1.06 s) | 100% (0.98 s) |
| heft3 robust (no slip rule) | 0% (retries gently, times out) | 100% (0.98 s) |
| heft4 oracle (slip rule) | 100% (1.06 s) | 100% (0.98 s) |
| heft4 robust (slip rule) | 100% (1.06 s) | 0% (100% slip at 0.26 s, 0 breaks) |

heft4 is the single-attempt G1 comparison on task A: oracle minus robust = 50 points. The robust
policy did not stop trying (time-outs ~0% throughout training); it gambles on heavy.

Multi-attempt (LAT-55 cherry-picked): `--attempts N`, `--policy lstm`, per-attempt evaluation.
Open question raised by the design, under test (heft5): the episode ends at the first success and the
policy sees the previous attempt's return for the whole next attempt, so a memoryless policy knows
in attempt 2 that attempt 1 failed. Against a robust policy whose attempt-1 choice is fixed, that
alone identifies the type.

**heft5** (robust MLP, N = 2 attempts, 300 iterations, one seed): 100% success on attempt 1 for
both types (4,096 cubes; attempt 2 never reached), so the held-return question above was not tested.
Per-step inspection (`modal_apps/heft_inspect.py --every 1`): the policy commands 20 N and lifts
while the fingers are still closing (about 0.18 s). At first touch the fragile cube is dragged up
about 2 mm and the heavy one is not (cube height 23.1 vs 21.0 mm, wrist force -1.7 vs -2.4 N); on the
next step the policy drops to 2.5 N on fragile cubes, whose measured finger force peaks at 2.3 N,
under the 3 N break threshold. The first contact is a probe that costs nothing, so task A admits
memoryless identification within one attempt, and the heft4 robust result (50%) reflects training,
not the task.
