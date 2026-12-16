# Literature and novelty memo (gate G0)

**Status:** 2026-12-16, LAT-53. Reading only; no code or experiments.

The question for G0 (proposal, design default 11): has anyone already studied **deliberate
probing + manipulation + an explicit cost sweep** together? Partial overlaps are recorded below
but do not block.

Every entry uses the same four dimensions:

- **Context:** what the policy conditions on at test time (demonstrations, own transitions,
  rewards, previous episodes/attempts).
- **Task and domain.**
- **Probing:** whether deliberate probing or exploration is studied as such, only emerges, or
  is absent.
- **Measure:** how adaptation is measured.

"Read in full" means the full text was read (arXiv HTML, or PDF text extraction). Where only the
abstract or snippets were available, the entry says so. Statements that a paper does not study
something mean "we found no ... in the text we read".

## 1. Core works

### LocoFormer (Liu, Pathak, Agarwal, 2025)

*LocoFormer: Generalist Locomotion via Long-context Adaptation.* arXiv:2509.23745 (preprint, Skild
AI). <https://arxiv.org/abs/2509.23745>. Read in full (HTML).

- **Context:** the policy's own states and actions, π(a_t | s_{0:t}, a_{0:t-1}). The context spans
  several trials in the same episode ("Memory persists across trials"), in a Transformer-XL
  cache of up to 896 steps (about 18 s at 50 Hz). We found no reward input to the policy and no
  demonstrations.
- **Task and domain:** legged and wheeled locomotion (velocity and goal tracking) on procedurally
  generated robots with randomised kinematics and dynamics. Sim on 10 unseen robots, plus real
  Unitree G1, H1, Go2 and Go2-W with knee lock, wheel lock, payload, stilts and cut legs.
- **Probing:** emerges; it is not studied as a controlled variable. The paper notes that
  "initial exploration may occasionally result in failures" and shows robots that fail early and
  stabilise by trial 4. We found no cost of exploration varied or swept.
- **Measure:** normalised goal displacement, zero-shot vs few-shot with a 5 s adaptation budget
  (Table 1: 0.96 vs 0.98, expert 0.99); survival vs adaptation budget (Fig. 4a); real-robot
  case studies are qualitative.
- **Training detail worth noting:** PPO; per episode an adaptation budget u ~ U(0, U) and a
  random number of trials from U(1..K), then a final trial; attention masked across episode
  boundaries; two-phase curriculum from short to long trials.

### RoboTTT (Jiang et al., 2026)

*RoboTTT: Context Scaling for Robot Policies.* arXiv:2607.15275 (preprint).
<https://arxiv.org/abs/2607.15275>. Read in full (HTML v1).

- **Context:** up to 8K timesteps of the policy's own images, proprioception and action chunks,
  compressed into test-time-trained fast weights. Human video demonstrations can also be in
  context (they update fast weights only). We found no rewards in context.
- **Task and domain:** real-robot bimanual manipulation (YAM tabletop), long multi-stage
  assembly (Pup Go Car, Circuit, Gear Bot). Trained by imitation; RL is named as future work.
- **Probing:** none found. "On-the-fly improvement" is DAgger distillation from human
  corrections (33% average gain); re-attempts after a missed screw are shown qualitatively. We
  found no identification of mass, friction or other hidden physical properties, and no cost
  trade-off.
- **Measure:** task completion / rubric scores, relative gains (87% over a single-step context
  baseline, 62% for 8K over 1K pretraining context). We found no per-attempt success curves.

### RL² (Duan et al., 2016)

*RL²: Fast Reinforcement Learning via Slow Reinforcement Learning.* arXiv:1611.02779.
<https://arxiv.org/abs/1611.02779>. Read in full (PDF text).

- **Context:** a GRU receives the next observation, previous action, previous reward and a
  termination flag. The hidden state is kept across episodes within a trial (one fixed MDP) and
  reset between trials. The objective is total reward over the trial, which the paper relates to
  minimising cumulative pseudo-regret.
- **Task and domain:** multi-armed bandits, small tabular MDPs, and visual maze navigation in
  ViZDoom (2 training episodes per maze, tested up to 5).
- **Probing:** studied as an exploration-exploitation problem. Bandits and MDPs are compared with
  Gittins index, Thompson sampling, UCB1, PSRL and others; in navigation the optimal strategy is
  to explore in episode 1 and exploit in episode 2. The horizon (number of episodes n) is varied;
  we found no explicit exploration-cost parameter.
- **Measure:** total reward normalised against Gittins (bandits); per-episode success rate,
  trajectory length, and the share of mazes where episode 2 is no longer than episode 1
  (navigation, Table 3).

### VariBAD (Zintgraf et al., 2020)

*VariBAD: A Very Good Method for Bayes-Adaptive Deep RL via Meta-Learning.* ICLR 2020,
arXiv:1910.08348. <https://arxiv.org/abs/1910.08348>. Read in full (PDF text).

- **Context:** an RNN encoder over the trajectory of states, actions and rewards produces a
  posterior q(m | τ_{:t}) over a task embedding; the policy conditions on the state and that
  posterior (mean and variance). A decoder that reconstructs past and future rewards/transitions
  trains the encoder and is not used at test time. No gradient updates at test time.
- **Task and domain:** 5×5 gridworld with a hidden goal; MuJoCo AntDir, HalfCheetahDir,
  HalfCheetahVel and Walker with randomised system parameters.
- **Probing:** studied directly. The objective is Bayes-optimal behaviour over a BAMDP horizon
  H⁺ = N × H (in the gridworld, N = 4 episodes of 15 steps). The gridworld compares variBAD to the
  exact Bayes-optimal policy and to posterior sampling (Fig. 1e). We found no exploration-cost
  sweep; the trade-off comes from the fixed horizon.
- **Measure:** average return per episode over the first several episodes/rollouts (gridworld:
  6 episodes; MuJoCo: first 5 rollouts, 5 seeds), against an oracle conditioned on the true task.

### RMA (Kumar, Fu, Pathak, Malik, 2021)

*RMA: Rapid Motor Adaptation for Legged Robots.* RSS 2021, arXiv:2107.04034.
<https://arxiv.org/abs/2107.04034>. Read in full (PDF text).

- **Context:** the last 50 states and actions (0.5 s), fed to a 1-D CNN adaptation module that
  regresses the extrinsics ẑ_t. Phase 1: PPO base policy with privileged extrinsics
  z_t = μ(e_t) (mass and its position, motor strength, friction, local terrain height; 17
  dims). Phase 2: supervised regression of z_t from history, on-policy, with the base policy
  driven by the current (initially random) estimator, so the data includes off-nominal states.
  No previous episodes, no rewards.
- **Task and domain:** quadruped locomotion (Unitree A1), RaiSim, real outdoor terrains.
- **Probing:** none. The estimator only sees what the base policy happens to do; we found no
  study of exploratory or probing actions. Adaptation is passive.
- **Measure:** success rate, time-to-fall, distance per terrain; a qualitative trace of ẑ_t
  changing on an oily surface (Fig. 4).

### DeepMind AdA (Adaptive Agents Team, 2023)

*Human-Timescale Adaptation in an Open-Ended Task Space.* arXiv:2301.07608.
<https://arxiv.org/abs/2301.07608>. Read in full (PDF text).

- **Context:** a Transformer-XL over embeddings of pixels, goal, hand, trial and time
  information, production rules, previous action and previous reward. Memory persists across k
  trials of one task (k ∈ {1..6} in training) and resets between episodes. (Note: AdA swaps the
  names "trial" and "episode" relative to RL².) Trained with Muesli, an automated curriculum and
  distillation; first-person demonstrations can also be put in context.
- **Task and domain:** XLand 2.0, a procedurally generated 3D world with hidden rules (which
  object combinations produce what); single- and multi-agent tasks. Not robotics.
- **Probing:** emerges and is described ("hypothesis-driven exploration", then exploitation and
  refinement, Fig. 1 and 7). It is not studied against a cost or compared to an optimum.
- **Measure:** last-trial score as a function of the number of trials k, including held-out
  k ∈ {8, 13}; scores normalised against an agent fine-tuned on the test tasks; median and 20th
  percentile across tasks; comparison with human players on 30 hand-authored tasks.

### Skild S1 (contrast)

*S1* blog post, Skild AI. <https://www.skild.ai/blogs/s1>. Read in full (blog; no paper found).

- **Context:** a video demonstration of the task (person or robot); the post calls it "a
  specification of the goal, not a trajectory to reproduce". We found no claim that S1
  accumulates its own experience in context; the post cites LocoFormer for that.
- **Task and domain:** manipulation, short skills to tasks of up to 10 minutes.
- **Probing:** none claimed. Retries after failures and robustness to moved or swapped objects
  are shown qualitatively.
- **Measure:** average cumulative per-step success on internal seen/unseen suites; ICL vs
  language-prompted VLA across data scales; one demo vs post-training on 1 to 2,000 demos.

S1 answers *what task* to do from context. This project asks *what object* the robot is
holding, from its own interaction.

## 2. Closely related work found while reading

Ordered by how close it comes to G0.

- **Denil et al., *Learning to Perform Physics Experiments via Deep RL*, ICLR 2017,
  arXiv:1611.01843.** Read in full (ar5iv). An LSTM agent (A3C) pushes blocks with fixed
  forces (or a "fist") to find the heaviest block or count rigid bodies in a tower, then
  outputs a label that ends the episode. Deliberate probing is the whole point, and the abstract
  says agents "balance the cost of gathering information against the cost of making mistakes".
  But: the actuator is direct forces on blocks, not a robot; the cost of information is set
  only through the discount factor, and we found only γ = 0.95 and 0.99 reported, not a
  systematic sweep; there is no comparison to an optimal decision. **This is the nearest prior
  work on the probing-and-cost side.**
- **Liang, Saxena, Kroemer, *Learning Active Task-Oriented Exploration Policies for Bridging the
  Sim-to-Real Gap*, RSS 2020, arXiv:2006.01952.** Read in full (ar5iv). A separate exploration
  policy, rewarded by downstream task regret, identifies masses (pouring, choosing which cup to
  lift and weigh) or friction and mass (dragging) on a real Franka; system identification and
  trajectory optimisation then do the task. Deliberate probing + manipulation, but a modular
  explore-then-act pipeline with a fixed exploration horizon; we found no cost sweep.
- **Aoyama et al., *Poke and Strike: Learning Task-Informed Exploration Policies*, CoRL 2025,
  arXiv:2509.00178.** Read in full (HTML). An LSTM exploration policy, trained by RL with rewards
  from the task policy's sensitivity to property errors, identifies friction, restitution, mass
  and centre of mass; an uncertainty threshold switches to a privileged task policy for a
  one-shot strike (KUKA iiwa). Deliberate probing + manipulation; one operating point is
  reported (exploration under 1.2 s, 90.1% success). We found no sweep of exploration cost or
  threshold, and no multi-attempt setting.
- **Amiri et al., *Multi-modal Predicate Identification using Dynamically Learned Robot
  Controllers*, IJCAI 2018.** Read in part (PDF text, method and setup). A MOMDP planner picks
  exploratory behaviours (lift, shake, press, ...) on a real arm to identify properties such as
  weight and contents; each action costs its duration, a correct report earns +500. Probing +
  manipulation + action costs, but planned rather than learned in context, and the costs are
  fixed from data, not swept.
- **Noseworthy, Shaw, Kessens, Roy, *Amortized Inference for Efficient Grasp Model Adaptation*,
  ICRA 2024.** Read in part (PDF text). A neural-process encoder infers mass, friction and
  centre of mass from grasp history; information-gain heuristics pick grasps; real Panda.
  Explicit belief and information gathering for grasping, but a planner, not an RL policy; we
  found no cost sweep.
- **Poddar et al., *Asymmetric On-Policy Distillation Learns In-Context Exploration* (ASTEROID),
  arXiv:2610.30105, 2026.** Read in full (HTML). A history-conditioned student imitates a
  clairvoyant expert on contexts it gathered itself; 11 environments including tactile pick,
  wrist-camera peg insertion and a real UR5e blind cube pick. Hidden variables are positions and
  layouts; we found no hidden mass, friction or fragility, no cost sweep, and no comparison to
  an optimal explore/commit decision. The authors describe the learned behaviour as resembling
  posterior sampling.
- **Gao et al., *Gated Memory Policy*, arXiv:2604.18933, 2026.** Read in full (HTML).
  Cross-trial manipulation with hidden friction (pushing, 6 trials), cloth mass (flinging) and
  surface friction (real casting). Imitation of scripted demonstrators that already search
  (e.g. binary search over push velocity). Probing is inherited from the demonstrator, not
  studied; success is over the last M trials; we found no per-trial curves.
- **Zhou et al., *MXI-PhysICL*, arXiv:2612.10457, 2026.** Read in full (HTML). Context built from
  routine interactions (a lift, a push) on the same object, to calibrate a different skill "on
  the first attempt without dedicated probing". MuJoCo only, flow-matching imitation, single
  success rates. Its finding that linear decodability of a parameter does not imply good control
  is relevant to our auxiliary-loss plans.
- **RoboQuest (Liu et al., arXiv:2610.10388, 2026).** Read in part (HTML). Benchmark of ten
  mobile manipulation tasks where agents must search, inspect or test and decide when to commit;
  one task (Odd Parcel) hides weight. Frontier multimodal agents and an SFT π0.5; a 200-decision
  budget, no per-action cost and no cost sweep found. Reports that agents stop exploring too
  early.
- **Abstract only (not fully read; flagged):** HORA, *In-Hand Object Rotation via Rapid Motor
  Adaptation* (Qi et al., CoRL 2022, arXiv:2210.04887), RMA for in-hand rotation with
  randomised mass, friction, shape; *Scaling Latent Motor Adaptation to Coordinated Bimanual
  Manipulation* (Joo et al., arXiv:2610.14833), RMA on ManiSkill lift/stack with randomised YCB
  mass and friction; *Dynamics as Prompts* (Zhang et al., arXiv:2410.20357), in-context sim-to-real
  system identification for scooping and air hockey; *In-Context Iterative Policy Improvement
  for Dynamic Manipulation* (Van der Merwe, Jha, CoRL 2025, arXiv:2508.15021); *In-Context
  Learning for Robots: Methods and Applications* (survey, arXiv:2609.36012). None of the
  abstracts claims deliberate probing with a cost sweep.

## 3. Comparison table

"Probing": D = deliberate probing studied; E = emerges, described but not studied; – = none
found. "Cost": whether a trade-off between information cost and failure cost is varied.

| Work | In context | Task / domain | Manip.? | Probing | Cost trade-off studied? | Adaptation measured by |
|---|---|---|---|---|---|---|
| LocoFormer 2025 | own states/actions, across trials | locomotion, sim + real | no | E | no | normalised displacement, survival vs adaptation budget |
| RoboTTT 2026 | own visuomotor history (8K), human video | bimanual assembly, real | yes | – | no | task score, relative gain |
| RL² 2016 | obs, prev. action, reward, done; across episodes | bandits, MDPs, maze nav | no | D (explore/exploit) | horizon only | normalised reward vs Gittins; per-episode success and length |
| VariBAD 2020 | belief over task from (s, a, r) history | gridworld, MuJoCo | no | D (vs Bayes-optimal) | horizon only | return per episode vs oracle and Bayes-optimal |
| RMA 2021 | last 50 states/actions | quadruped, sim + real | no | – | no | success, time-to-fall, distance |
| AdA 2023 | obs, prev. action, reward, trial info; across trials | XLand 3D tasks | no | E | no | last-trial score vs number of trials, percentiles, humans |
| S1 (blog) | video demonstration | manipulation, real | yes | – | no | per-step success, demo efficiency |
| Denil 2017 | own obs (LSTM), one episode | simulated blocks, direct forces | no (not a robot) | D | partly: two discount values | P(correct label), episode length |
| Liang 2020 | exploration trajectory → sys-ID | pouring, dragging, real Franka | yes | D (separate policy) | no (fixed horizon) | task regret / error |
| Poke and Strike 2025 | own history (LSTM) → property estimate | striking, real iiwa | yes | D (separate policy) | no (one threshold) | success, exploration time |
| Amiri 2018 | belief in MOMDP planner | property identification, real arm | yes | D (planned) | fixed action costs, not swept | accuracy, total cost |
| ASTEROID 2026 | own (o, a, r) history, across episodes | gridworlds, nav, pick, real UR5e | partly | D (via distillation) | no | return / success over episodes |
| Gated Memory Policy 2026 | own obs/actions across trials | push, fling, cast | yes | inherited from demos | no | success over last M trials |
| MXI-PhysICL 2026 | routine lift/push history | sliding, placement, sim | yes | avoided by design | no | single success rate |
| **This project** | own (o, a), prev. reward, attempt flag; across N = 4 attempts | Franka ball lift, sim | yes | D (Stage B) | **yes: probe cost × failure cost grid, vs analytical optimum** | success vs attempt number; match to optimal decision |

## 4. Differentiation statement

We found no work that combines all three G0 elements. Deliberate probing for hidden physical
properties has been learned for manipulation, but as a separate exploration policy or planner
followed by a task controller (Liang et al. 2020; Aoyama et al. 2025; Amiri et al. 2018;
Noseworthy et al. 2024), and none of these varies the cost of probing against the cost of
failure. The only learned agent we found that trades information cost against mistake cost is
Denil et al. (2017), which pushes simulated blocks rather than controlling a robot, sets the
cost only through the discount factor, and does not compare to an optimal decision. In-context
adaptation from the robot's own experience across attempts exists for locomotion (LocoFormer)
and, by imitation of scripted searchers, for manipulation (Gated Memory Policy), but neither
studies probing as a controlled variable. Proposed contribution sentence:

> A single RL policy that, at fixed weights, learns within one episode whether a hidden-property
> object is worth probing before committing to a grasp, and whose probe-or-commit decision we
> test against the analytically optimal decision across a sweep of probe cost and failure cost;
> nearest prior work: Denil et al. (2017) for learned, cost-sensitive experimentation outside
> robotics, and LocoFormer (2025) for in-context adaptation from own experience in locomotion.

## 5. Design ideas to borrow

1. **Bayes-optimal reference over the whole episode, not one attempt** (VariBAD's H⁺ = N × H;
   RL²'s comparison against Gittins) → **LAT-56.** With N = 4 attempts and the same ball after
   a failure, a committed grip that fails is itself a probe: a break reveals "fragile", a slip
   reveals "heavy", and the remaining attempts can then succeed. The analytical model should
   compute the optimal policy over the full N-attempt episode, so the grid compares heft-first
   against commit-and-learn-from-failure, not only heft against blind commit. Adding a posterior
   sampling ("guess a type, commit, update") row next to the best fixed commit gives the
   reference that ASTEROID-style behaviour would reach.
2. **Cost through an explicit per-step penalty, discount fixed** (Denil et al. used the discount
   factor as the cost knob) → **LAT-56, LAT-61.** Keep γ identical across grid cells and vary
   only the per-step penalty and failure cost (design default 3), so the analytical model and
   the RL objective measure the same thing.
3. **Cross-attempt memory and attempt flags** (RL²'s previous reward + termination flag;
   LocoFormer's cache kept across trials with attention masked at episode boundaries; AdA's
   trial-index input) → **LAT-55.** The wrapper should emit the previous reward and an
   attempt-boundary flag (already design default 4), keep policy memory across attempts and
   reset it between episodes. LocoFormer and AdA both train on a random number of trials; this
   supports keeping random N as the planned ablation, not changing the default.
4. **AdA's evaluation protocol** → **LAT-63, LAT-64 and the M2/M3 evaluation.** Report
   success against attempt number (already the main metric) and also last-attempt success as a
   function of N, including an N not seen in training; normalise against the oracle (AdA
   normalises against a fine-tuned agent); report a low percentile across property settings,
   not only the mean.
5. **RMA's estimator recipe for the RMA-style baseline** → **baselines** (LAT-62 builds the
   robust/oracle launcher; no ticket yet exists for the RMA-style baseline). Train the estimator
   on-policy with the base policy driven by the estimator's own predictions, as RMA does, so it
   sees off-nominal histories. RMA is passive by construction: the estimator sees only what the
   base policy does, and the oracle base policy has no reason to heft. We therefore expect the
   RMA-style baseline to adapt in Stage A and not to probe in Stage B, which makes it the right
   foil for the headline.
6. **Make a heft informative in the observation** (MXI-PhysICL: a lift reveals load through
   wrist torque; Poke and Strike and Liang et al. identify mass from interaction forces) →
   **LAT-59, LAT-60.** The policy observation must include a signal that differs between heavy
   and fragile balls during a gentle lift (finger contact force, commanded vs measured gripper
   width, or object slip relative to the fingers). Otherwise Stage B cannot be solved by probing.
7. **Auxiliary property loss, with a warning** (VariBAD's decoder; MXI-PhysICL's finding that
   linear decodability does not imply good control) → the G2 fix list in the proposal. An
   auxiliary loss on the hidden properties is a sensible fix, but probe accuracy on the latent
   should not be read as evidence of adaptation; report task success alongside it.

## 6. Access notes

- Fully read: LocoFormer, RoboTTT, RL², VariBAD, RMA, AdA, S1 blog, Denil et al., Liang et al.,
  Poke and Strike, ASTEROID, Gated Memory Policy, MXI-PhysICL.
- Read in part: Amiri et al. (method and setup), Noseworthy et al. (abstract, introduction,
  experiments skimmed), RoboQuest (first ~100k characters of the HTML).
- Abstract only: HORA, bimanual RMA, Dynamics as Prompts, In-Context Iterative Policy
  Improvement, the ICL-for-robots survey.
- S1 has no technical paper that we found; the entry rests on the blog.
- The search was by keyword and covers arXiv up to mid-December 2026; a paper under review that
  is not yet public would not be found.

## G0: proceed

We found no work that has deliberate probing, manipulation and an explicit cost sweep together,
which is the agreed bar for "already done". The partial overlaps fall into three groups, and each
lacks at least one element. Learned or planned probing in manipulation (Liang 2020, Poke and
Strike 2025, Amiri 2018, Noseworthy 2024) uses a separate explore-then-act pipeline with fixed
costs. Cost-sensitive learned experimentation (Denil 2017) is not robot manipulation and has no
real sweep or optimum. In-context adaptation from own experience (LocoFormer, Gated Memory
Policy, AdA) lets exploration emerge without studying it. The planned design needs no change.
Two refinements tighten the claim, and both belong to existing tickets: LAT-56 should compute
the optimum over the full N-attempt episode, including commit-and-learn-from-failure (idea 1),
and the cost knob should be the per-step penalty with γ fixed (idea 2).
