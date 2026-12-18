# In-context probing

**Status:** plan of record, 2026-12-16. Window: 2026-12-16 to 2027-03-31.

> **Revision 2026-12-18.** The task is now task A, the heft lift (`docs/heft_lift.md`). It
> replaces Stages A and B on the full lift; why is in `docs/decisions.md`. The hand starts around
> a cube that is heavy or fragile; a slip ends the attempt with no cost. G1 runs on task A; M2 runs
> in-context learning over attempts on task A; Stage A (continuous mass and friction) is dropped
> for now. Thresholds and gates below are unchanged. Open: what the policy sees between attempts
> (design default 4), because a held previous return may let a memoryless policy solve attempt 2.

## Question

Can a robot work out an unfamiliar object's hidden physical properties from its own
interaction, within one episode and with fixed weights, and learn to probe on purpose when
probing pays off?

A policy is trained across a family of balls whose mass, friction and fragility are hidden and
randomised. At test time it faces one ball and must work out what it is dealing with from its
own observations and actions over several attempts. This is in-context learning from the
robot's own experience. It differs from in-context imitation (Skild S1, where a demonstration
in context says *what* task to do). The closest prior work, LocoFormer (arXiv 2509.23745),
adapts from accumulated experience in locomotion.

## Task

A Franka arm lifts a ball, in Isaac Lab 2.3.2 / Isaac Sim 5.1 on Modal.

- **Stage A (passive adaptation):** continuous hidden mass and friction, mild failure cost.
  Ordinary interaction already reveals the properties.
- **Stage B (deliberate probing):** identical-looking balls that are either *heavy* (slip
  unless gripped hard) or *fragile* (break if gripped hard). No single grip works for both. A
  drop or a break ends the attempt. A gentle test lift (a heft) reveals the type. Because the
  property is binary, the optimal probe-or-commit decision is computable for every setting of
  probe cost and failure cost; we sweep that grid and compare.

## Methods

Same PPO and simulation budget for all:

1. **Robust:** memoryless, domain randomised (floor).
2. **Oracle:** given the true properties (ceiling).
3. **RMA-style:** estimates the properties from recent history.
4. **In-context:** GRU, then transformer, over episodes of several attempts at the same ball.

Main metric: success against attempt number, at fixed weights.

## Success criteria

- **Headline:** in Stage B the in-context policy reaches at least 80% of oracle success
  (robust is near 50%), and its probe-or-commit decision matches the analytical optimum in at
  least 80% of grid cells, with at least 5 seeds per cell.
- **Floor:** in Stage A the in-context policy closes at least 50% of the robust-to-oracle gap,
  and success rises with attempt number at fixed weights.
- **Off-ramps:** adaptation without probing → publish passive adaptation plus a map of where
  probing fails. No adaptation → publish when a robust policy suffices (the robust-to-oracle
  gap across property ranges).
- **Generalization:** the method carries over to a second task (Baoding with randomised ball
  mass, or a box with a hidden centre of mass; gate G4 decides).

## Milestones and gates

- **M0 Setup and novelty check.** Literature memo; ball-lift environment.
  **G0:** nobody has studied deliberate probing + manipulation + a cost sweep together →
  proceed; otherwise sharpen the differentiation first.
- **M1 Does the hidden property matter?** Robust and oracle on both stages; analytical model.
  **G1:** Stage B oracle minus robust ≥ 20 points → proceed; otherwise widen ranges or tighten
  thresholds once; still no gap → off-ramp.
- **M2 Passive in-context adaptation (Stage A).**
  **G2:** gap closed ≥ 50% → M3; 20–50% → one week of fixes (privileged critic, auxiliary
  property loss, longer context); < 20% → off-ramp.
- **M3 Deliberate probing (Stage B, cost grid).**
  **G3:** matches the optimum in ≥ 80% of cells → headline; otherwise floor result plus the
  failure map.
- **M4 Generalization.** **G4:** Baoding rotations collapse under ball-mass scaling → transfer
  to Baoding; otherwise box with a hidden centre of mass.
  **Stretch (second embodiment, agreed 2026-12-16):** a humanoid lifting a box with hidden mass
  or centre of mass, as a secondary result that probing carries over to another body. Starts only
  after G1 passes; no tickets until then. The box must be too big or heavy for a two-arm hug
  with a wide stance to be safe for every hidden case, or a single robust action covers all
  cases and probing no longer pays. Not part of the main result: balance and whole-body failures
  would blur the success-vs-attempt curve, and training is far slower.
- **M5 Write-up.**

## Design defaults (agreed 2026-12-16)

1. After a slip or break, the next attempt uses the same ball (same hidden properties, fresh copy).
2. An episode is up to N = 4 attempts at the same ball and **ends at the first success**
   (revised 2026-12-16: with summed attempts, LAT-56 showed the probe decision equals the
   single-attempt one, so failing to learn never competes with probing). Random N is a later ablation.
3. Probing costs time: a tunable per-step penalty and a time limit per attempt. The analytical
   model counts a heft as its duration times the penalty.
4. Between attempts the policy sees the previous reward and an attempt-boundary flag only (RL²),
   not a categorical outcome.
5. Stage A: a slip ends the attempt, with a mild cost.
6. Break threshold applies to finger-ball grip force only; table impacts do not break the ball.
7. Stage B fragility threshold is fixed, so the hidden property is binary.
8. The analytical robust policy is the best fixed commit.
9. G1 runs use single-attempt episodes; success = first attempt succeeds.
10. 5 seeds per cell, raised to 10 if the seed spread blurs the gap.
11. G0 counts as "already done" only if deliberate probing, manipulation and a cost sweep all appear together.
12. G4: mass-sensitive if rotations at 0.5× or 2× fall below half the 1× value, or drops rise
    clearly above baseline; run both published checkpoints.
13. A G1 retest, if needed, is a follow-up ticket.
14. The policy observes the measured contact force on each finger (agreed 2026-12-16): a gentle
    lift must feel different for heavy and fragile balls, or probing cannot help. This is sensing,
    not a leak of the hidden properties.
