"""Franka lift env with hidden object properties: Isaac Lab's Franka cube-lift task whose cube has
mass, friction and fragility hidden per env (sampled at every reset). Code names still say "ball".

The `policy` observation group is the stock one plus the measured finger-ball normal force on each
finger; it never sees the hidden properties. The `privileged` group holds them for the oracle and
RMA-style learners. Every cube looks the same.

Gripper (LAT-60): the stock binary gripper is replaced by one grip-force action, a feed-forward effort
on both finger joints with no position stiffness. The robot is otherwise stock. See docs/decisions.md.
"""


import isaaclab.envs.mdp as isaaclab_mdp
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab_assets.robots.franka import FRANKA_PANDA_CFG
from isaaclab_tasks.manager_based.manipulation.lift.config.franka.joint_pos_env_cfg import FrankaCubeLiftEnvCfg

from . import mdp
from .hidden import StageACfg, StageBCfg

# The object is Isaac Lab's stock lift cube. A ball (radius 2.5 cm) with a modified robot (finger pads,
# gripper-down start pose, robot gravity off) did not learn even with the stock rewards: see
# docs/decisions.md, 2026-12-17.
# Grip: one action; +1 pushes each finger closed with GRIP_FORCE_MAX newtons, -1 pushes it open.
# Holding mass m with friction mu needs about m * 9.81 / (2 * mu) N per finger in theory; on the cube the
# scripted check needed 1.0-2.0x that (finger-cube friction combines both materials), so in Stage A the
# heaviest, most slippery cubes may need more than 20 N.
GRIP_FORCE_MAX = 20.0
# Stiffness 0 so the command is a force, not a position; implicit damping only slows the fingers
# (free closing speed about force / damping, so 2 m/s at full force).
FINGER_DAMPING = 10.0
# Franka "ready" pose, gripper pointing straight down. Only the scripted checks use it (modal_apps/);
# the env starts in the stock pose.
FRANKA_READY_POSE = {
  "panda_joint1": 0.0, "panda_joint2": -0.785, "panda_joint3": 0.0, "panda_joint4": -2.356,
  "panda_joint5": 0.0, "panda_joint6": 1.571, "panda_joint7": 0.785,
}
FINGER_SENSORS = ("left_finger_contact", "right_finger_contact")
# Slip (see mdp.ball_outcomes): grasped = both fingers above CONTACT_FORCE; a grasped ball moving more than
# SLIP_DISTANCE relative to the fingertip point, or a ball grasped above LIFT_HEIGHT falling below
# DROP_HEIGHT, is a slip event. The stock task counts a ball as lifted above 0.04 m.
CONTACT_FORCE = 0.2  # N
SLIP_DISTANCE = 0.02  # m
LIFT_HEIGHT = 0.06  # m above the env origin; the resting cube's centre is at 0.021 m
DROP_HEIGHT = 0.04  # m
# Success: gripped (both fingers above CONTACT_FORCE) with the ball centre above SUCCESS_HEIGHT for
# SUCCESS_HOLD_S; ends the attempt with SUCCESS_BONUS. Failure costs are multiples of the bonus, the
# unit of docs/probe_model.md. The bonus exceeds the shaped lift reward the policy forgoes by ending
# early (about 0.5 per step, so about 25 discounted at gamma 0.98).
SUCCESS_HEIGHT = 0.15  # m above the env origin
SUCCESS_HOLD_S = 0.5
SUCCESS_BONUS = 50.0
COST_RAMP_ITERS = (300, 800)
PPO_STEPS_PER_ITER = 24  # num_steps_per_env of the stock lift PPO config (icp.agents)


@configclass
class PrivilegedCfg(ObsGroup):
  hidden = ObsTerm(func=mdp.hidden_props)

  def __post_init__(self):
    self.enable_corruption = False
    self.concatenate_terms = True


@configclass
class BallLiftStageAEnvCfg(FrankaCubeLiftEnvCfg):
  def stage_cfg(self) -> StageACfg | StageBCfg:
    return StageACfg()

  def __post_init__(self):
    super().__post_init__()
    self.scene.robot = FRANKA_PANDA_CFG.replace(
      prim_path="{ENV_REGEX_NS}/Robot",
      spawn=FRANKA_PANDA_CFG.spawn.replace(activate_contact_sensors=True),
      actuators={
        **FRANKA_PANDA_CFG.actuators,
        "panda_hand": ImplicitActuatorCfg(
          joint_names_expr=["panda_finger_joint.*"], stiffness=0.0, damping=FINGER_DAMPING,
          effort_limit_sim=GRIP_FORCE_MAX,
        ),
      },
    )
    # One sensor per finger: a filtered sensor matching both fingers needs one filter entry per body.
    for side in ("left", "right"):
      setattr(self.scene, f"{side}_finger_contact", ContactSensorCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/panda_{side}finger", filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
      ))
    self.actions.gripper_action = mdp.GripForceActionCfg(
      asset_name="robot", joint_names=["panda_finger.*"], scale=-GRIP_FORCE_MAX,  # finger joints close toward 0
    )
    self.observations.policy.finger_force = ObsTerm(
      func=mdp.finger_contact_force,
      params={"sensor_names": FINGER_SENSORS, "scale": 1.0 / GRIP_FORCE_MAX, "clip": 2.0},
    )
    self.events.hidden_props = EventTerm(func=mdp.apply_hidden_props, mode="reset", params={"stage_cfg": self.stage_cfg()})
    self.observations.privileged = PrivilegedCfg()
    # The stock curriculum raises the action-rate and joint-velocity penalties 1000x (to -0.1) after
    # 10,000 env steps (PPO iteration ~417). In the first pilot it pushed 3 of 4 runs that had not
    # learned to lift by then into standing still. Keep the base weights (-1e-4) throughout.
    self.curriculum.action_rate = None
    self.curriculum.joint_vel = None

    # Success ends the episode; slips and breaks are recorded as events and do not (see mdp.ball_outcomes).
    step_dt = self.sim.dt * self.decimation
    self.terminations.success = DoneTerm(
      func=mdp.ball_outcomes,
      params={"sensor_names": FINGER_SENSORS, "contact_force": CONTACT_FORCE, "slip_distance": SLIP_DISTANCE,
              "lift_height": LIFT_HEIGHT, "drop_height": DROP_HEIGHT,
              "break_force": getattr(self.stage_cfg(), "break_force", float("inf")),
              "height": SUCCESS_HEIGHT, "hold_steps": round(SUCCESS_HOLD_S / step_dt)},
    )
    # A broken ball earns no lift or goal-tracking reward.
    self.rewards.lifting_object.func = mdp.lifted_if_intact
    self.rewards.object_goal_tracking.func = mdp.goal_distance_if_intact
    self.rewards.object_goal_tracking_fine_grained.func = mdp.goal_distance_if_intact
    # One-off outcome rewards, in episode-reward units: the reward manager multiplies by the step dt. For
    # scale, holding the ball lifted earns 15 per second. A failure costs c_f per event.
    self.rewards.success_outcome = RewTerm(
      func=isaaclab_mdp.is_terminated_term, params={"term_keys": "success"}, weight=SUCCESS_BONUS / step_dt,
    )
    for event, c in self.failure_costs().items():
      setattr(self.rewards, f"{event}_outcome", RewTerm(
        func=mdp.failure_event, params={"event": f"{event}_event"}, weight=-c * SUCCESS_BONUS / step_dt,
      ))
    # Failure costs start at 0 and fragile balls unbreakable; both reach their values between
    # COST_RAMP_ITERS PPO iterations (training only: the evaluator removes the ramp).
    self.curriculum.failure_ramp = CurrTerm(
      func=mdp.failure_ramp,
      params={"term_names": tuple(f"{e}_outcome" for e in self.failure_costs()),
              "start_step": COST_RAMP_ITERS[0] * PPO_STEPS_PER_ITER, "end_step": COST_RAMP_ITERS[1] * PPO_STEPS_PER_ITER,
              "break_force_start": GRIP_FORCE_MAX},
    )

  def failure_costs(self) -> dict[str, float]:
    """Failure cost per event, in units of the success bonus (c_f in docs/probe_model.md)."""
    return {"slip": 0.2}  # Stage A: mild; fragile balls never occur


@configclass
class BallLiftStageBEnvCfg(BallLiftStageAEnvCfg):
  def stage_cfg(self) -> StageACfg | StageBCfg:
    return StageBCfg()

  def failure_costs(self) -> dict[str, float]:
    # c_f = 1 is the default for G1; M3 sweeps it.
    return {"slip": 1.0, "ball_break": 1.0}
