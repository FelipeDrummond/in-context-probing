# Task B (draft): carry and place a box with hidden moving contents

**Status:** design draft, 2026-12-18; nothing built. Replaces task A as the main task if Felipe
approves. Why task A failed: `docs/decisions.md` (2026-12-18). Rule learned there: a memoryless
policy must be tried first, on any task, before memory.

## Question

Can a robot holding a closed box work out what is inside from how the box responds to its own
motion, remember it once the response has died out, and change how it carries and places the box,
with fixed weights? Which memory a policy needs for this (none, a window of recent observations, a
recurrent state, attention over the episode), and why.

## Task

- The Franka starts holding a closed box above a table (no reach or grasp phase, as in task A). The
  box looks the same in every episode.
- Goal: put the box upright on a shelf spot and let go, within a time limit. Failure: the box tips
  over after release, slips or twists in the grasp, or hits the shelf.
- Reward: success bonus, time cost, a small penalty on jerk. Nothing rewards shaking or probing.
- Observation (all policies): arm joint state, fingertip pose, finger positions and forces, wrist
  force and torque, box pose (vision stand-in), last action. Oracle: also the hidden parameters.

## Hidden contents: one parametric family

An internal mass m_c on a horizontal 2-D slide inside the box, with per-env stiffness k, damping c,
friction and end-stop gap. Each setting stands in for one kind of contents, as in the sloshing
literature's mechanical equivalents:

| Type | k | Damping | Behaviour |
|---|---|---|---|
| rigid | very high | – | moves with the box |
| loose mass | 0 | friction, end stops | slides and hits the walls |
| oscillator (slosh/pendulum stand-in) | m_c (2π f)², f 1.5-3 Hz | ratio ζ | rings, then settles |

Also hidden: m_c (0.3-1 kg; box shell about 0.3 kg) and the rest position (centre of mass offset).
One articulation with per-env joint parameters, so all envs share one asset (Isaac Lab cloning).
A pendulum of length L behaves like k = m_c g / L for small swings (L 2-10 cm gives f 1.6-3.5 Hz).

## Leak analysis (where the type shows up, and for how long)

| Phase | What the wrist reads | Separates the types? |
|---|---|---|
| holding still, contents settled | total weight and centre of mass | **no**: a rigid box and a settled oscillator or loose mass at the same offset read the same |
| shake (policy-chosen) | rigid: nothing extra; loose: impacts at the end stops; oscillator: ringing at f | **yes**, about 1-3 N at 3 m/s² for m_c 0.3-1 kg |
| after the shake | the ringing decays: to 5% in 3/(ζ 2π f) | yes while it lasts |
| fast transfer | same signatures, excited by the motion | yes, but only once the motion has started |
| release | the box alone on the shelf; it tips if the internal horizontal force exceeds about (m_box + m_c) g a / h (about 2-3 N for a 6-10 cm wide, 24 cm tall box) | too late |

Ringing time to 5% of its amplitude:

| f | ζ = 0.02 | 0.05 | 0.1 | 0.3 |
|---|---|---|---|---|
| 1.5 Hz | 15.9 s | 6.4 s | 3.2 s | 1.1 s |
| 3.0 Hz | 8.0 s | 3.2 s | 1.6 s | 0.5 s |

**Design constraints that follow:**
1. **Damping ratio about 0.2-0.4.** Lighter damping keeps the ringing visible for most of the episode,
   and a memoryless policy reads the type from the current wrist force (task A's failure again).
2. **Decisions taken from rest.** The type must matter for choices made while the contents are settled:
   how hard to start the transfer (a loose mass slams into the wall, an oscillator is excited at f, a
   rigid box can go fast) and when to let go. Once a fast motion has started, the impulse can no
   longer be undone.
3. **More than one such decision per episode** (start of transfer, approach to the shelf, release),
   spaced by more than the ringing time. A memoryless policy must then shake again before each one,
   paying the time each time; a policy with memory shakes once. This is the graded, testable form of
   "memory pays": same success, less time and fewer probes.
4. **Probing cost is a knob:** the time cost per second and the jerk penalty set how expensive a shake
   is. Sweeping it should move the policies between "shake once", "shake before every decision" and
   "never shake, move slowly" (the robust gamble).
5. **Leak to watch:** any slow, safe motion also excites the contents a little. If a weak signal during
   ordinary motion is enough, a short window suffices. The first experiment checks this directly.

## Policies and predictions

| Policy | Memory | Prediction if the design works |
|---|---|---|
| oracle MLP | (knows the type) | best success and time; never shakes |
| robust MLP | none | either slow and safe for all types, or shakes before every decision |
| frame-stack MLP, k = 10, 25, 50 steps | window of k steps (0.2-1 s) | as robust while k is shorter than the gap between shake and decision; matches LSTM once k covers it, at a much larger input |
| LSTM | recurrent state | shakes once, then fast and type-appropriate; near oracle success, slower by one shake |
| transformer | attention over the last K steps (K covers the episode) | like LSTM; better if decisions come long after the shake |

Every policy sees its own last action, so a response can be read against the motion that caused it.

**Training must not decide the result:**
- LSTM: rollout chunks (num_steps_per_env) at least as long as the gap between shake and decision, so
  gradients cross it. The current 24 steps (0.48 s) are too short.
- Transformer: context K at least as long as that gap; PPO stores the window per sample, or replays
  sequences. rsl_rl 3.0.1 has no transformer policy: about a day to write, plus tuning (plain
  transformers are unstable under PPO; Parisotto et al. 2019 needed gating).
- Same PPO settings, sample budget and seeds for all.

## Related work and where this fits

- **Identifying contents or properties by shaking, as perception:**
  - [Chen et al. 2025](https://arxiv.org/abs/2410.03920): mass and elasticity from joint encoders and differentiable simulation.
  - [Shake to Learn](https://arxiv.org/abs/2609.20970): a scripted shake of a soft arm; centre of mass from the ringdown.
  - [Touch to Trust](https://arxiv.org/abs/2612.27750): a scripted sideways shake detects free liquid; a tabular learner decides when to probe.
  - Older multimodal exploration work (shaking capsules to classify contents by sound).

  In all of these, the probe is scripted and the property is estimated explicitly. None learns the probe end to end, then carries the information in memory and changes the motion.
- **Moving liquids without sloshing:** [Fetch My Beer](https://arxiv.org/abs/2609.18119) (diffusion policy, no probing or identification).
- **In-context memory policies:** [Gated Memory Policy](https://arxiv.org/abs/2604.18933) (imitation; adapts fling speed to unknown cloth mass).
- **Comparisons of memory architectures in RL** (frame stacks, LSTM, transformer) exist on general partial-observability benchmarks, not on physical identification tasks where the gap between probe and decision is controlled.

**Claim to test:** RL learns when and how to shake a box to find out what is inside, keeps that
knowledge once the response has died out, and uses it to carry and place the box. How much memory
pays depends on the cost of probing and on how long after the probe the decision comes.

## First steps, each gated on the previous

1. **Scripted check** (as `heft_check.py`): for each type, does a fixed fast transfer or early release
   fail, and a slow or late one succeed? Does a fixed shake separate the types in the wrist force at
   ζ 0.3? Do rigid and settled boxes read the same at rest?
2. **Memoryless MLP and oracle**, one seed each, short runs. If the MLP matches the oracle, stop and
   redesign (task A lesson).
3. **Frame-stack MLP and LSTM** with long rollout chunks.
4. **Transformer** only if 3 separates frame stacks from the LSTM.

## Open decisions (Felipe)

1. The box starts already grasped (as in task A), or the robot grasps it first.
2. Hidden types as three discrete classes with continuous parameters, or one continuous family.
3. Whether Stage 2 adds a second property (for example box friction on the shelf) for
   goal-dependent probing.

## Scripted check results (2026-12-19)

- Grasp: holds at 20 N per finger, tilt under 2°, after two geometry fixes (grasp the top 4 cm;
  contents and transfer along the finger axis).
- Type from the wrist force (linear classifier, chance 33%): 97% during and just after a 0.4 s shake,
  37% at rest 0.7 s later, 46% just after reset.
- Carrying and placing (`modal_apps/box_place_check.py`, 2,700 carries): **100% success for every
  type, speed (0.1-0.5 m/s) and release delay (0-1 s)**; no box tipped. The contents type does not
  change what works.

Why, and what it implies: the box tips after release only if the contents are still moving then,
and moving contents show in the wrist force at that moment. So "when to let go" depends on the
current state, which a memoryless policy sees; it can never need memory. Only choices made from rest
whose harm comes at once (an impulse at the start or stop of a fast move) depend on the type itself.

### Lower grip (8 N per finger, `--grip 8`)

Success 65-90% in every cell, tips 10-25%, and the box sinks 1-3 cm in the grasp (90th percentile)
for **all three types, rigid included, even at the slowest speed**. Loose contents are at most ~10
points worse on fast carries (e.g. 0.5 m/s, 0.5 s wait: rigid 75%, loose 66%, oscillator 80%).
The failures follow the total mass (0.6-1.3 kg against a friction capacity of about 16 N), not the
contents type, and mass is visible in the wrist force at rest. So a lower grip does not create a
decision that needs the type; it creates one that needs the mass, which needs no memory.

### Fixed contents mass (0.7 kg), 10 N grip (`--grip 10 --mass 0.7`)

All 2,700 carries succeed apart from ~3% time-outs for the oscillator at 0.3-0.5 m/s with a 1 s
wait. The box sinks under 5 mm in the grasp. The type changes only the **time** to a settled
placement at 0.3-0.5 m/s: loose ~3.35 s, rigid ~3.8 s, oscillator ~4.3 s (0 s wait), because an
oscillating box keeps swaying after the stop and the success check needs it upright and still.
That delay is visible as box motion at the moment it matters, so it does not need memory either.
