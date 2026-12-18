"""Franka ball-lift env: Isaac Lab's Franka cube-lift task with the cube replaced by a ball whose
mass, friction and fragility are hidden per env (sampled at every reset).

The `policy` observation group is the stock one plus the measured finger-ball normal force on each
finger; it never sees the hidden properties. The `privileged` group holds them for the oracle and
RMA-style learners. Every ball looks the same.

Gripper (LAT-60): the stock binary gripper is replaced by one grip-force action, a feed-forward effort
on both finger joints with no position stiffness. Each finger gets a flat collision pad, and the robot
has no gravity (as with the real Franka's gravity compensation). See docs/decisions.md.
"""

import copy

import isaaclab.envs.mdp as isaaclab_mdp
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab_assets.robots.franka import FRANKA_PANDA_CFG
from isaaclab_tasks.manager_based.manipulation.lift.config.franka.joint_pos_env_cfg import FrankaCubeLiftEnvCfg

from . import mdp
from .hidden import StageACfg, StageBCfg

BALL_RADIUS = 0.025  # m; Franka fingers open to 0.08 m in total
# PhysX has no rolling resistance; angular damping keeps a nudged ball from rolling off the table.
BALL_ANGULAR_DAMPING = 2.0
BALL_COLOR = (0.8, 0.3, 0.1)
# The Franka USD's fingers have friction 0.5; with the ball's "min" combine mode they must be at least
# as grippy as the grippiest ball, or the finger-ball friction collapses to 0.5.
FINGER_FRICTION = 1.5
# Grip: one action; +1 pushes each finger closed with GRIP_FORCE_MAX newtons, -1 pushes it open.
# Holding a ball of mass m with friction mu needs about m * 9.81 / (2 * mu) N per finger
# (1 kg at mu = 0.3: 16.4 N), so 20 N covers Stage A.
GRIP_FORCE_MAX = 20.0
# Low-pass filter on the grip command (s), see mdp.GripForceAction. 0.2 s cuts step-to-step noise
# about 4x (sqrt(a / (2 - a)), a = 0.02 / 0.2) and a full squeeze still builds in about 0.5 s.
GRIP_TIME_CONSTANT = 0.2
# Stiffness 0 so the command is a force, not a position; implicit damping only slows the fingers
# (free closing speed about force / damping, so 2 m/s at full force).
FINGER_DAMPING = 10.0
# Franka "ready" pose, gripper pointing straight down (the lift task's default pose tilts it ~45 deg).
# The env's default (start) pose; the arm action is relative to it.
FRANKA_READY_POSE = {
  "panda_joint1": 0.0, "panda_joint2": -0.785, "panda_joint3": 0.0, "panda_joint4": -2.356,
  "panda_joint5": 0.0, "panda_joint6": 1.571, "panda_joint7": 0.785,
}
FINGER_SENSORS = ("left_finger_contact", "right_finger_contact")
# Slip (see mdp.ball_slip): grasped = both fingers above CONTACT_FORCE; a grasped ball moving more than
# SLIP_DISTANCE relative to the fingertip point, or a ball grasped above LIFT_HEIGHT falling below
# DROP_HEIGHT, ends the attempt. The stock task counts a ball as lifted above 0.04 m.
CONTACT_FORCE = 0.2  # N
SLIP_DISTANCE = 0.02  # m
LIFT_HEIGHT = 0.06  # m above the env origin; the resting ball's centre is at about 0.022 m
DROP_HEIGHT = 0.04  # m
# Success: gripped (both fingers above CONTACT_FORCE) with the ball centre above SUCCESS_HEIGHT for
# SUCCESS_HOLD_S; ends the attempt with SUCCESS_BONUS. Failure costs are multiples of the bonus, the
# unit of docs/probe_model.md. The bonus exceeds the shaped lift reward the policy forgoes by ending
# early (about 0.5 per step, so about 25 discounted at gamma 0.98).
SUCCESS_HEIGHT = 0.15  # m above the env origin
SUCCESS_HOLD_S = 0.5
SUCCESS_BONUS = 50.0
GRASP_REWARD = 4.0  # per second with both fingers on the ball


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
      # Start with the gripper pointing down: from the stock pose (tilted ~45 deg) a squeezed ball slides
      # off the fingers, and in the first pilots 7 of 8 runs never found a lift.
      init_state=FRANKA_PANDA_CFG.init_state.replace(
        joint_pos={**FRANKA_PANDA_CFG.init_state.joint_pos, **FRANKA_READY_POSE}),
      # No gravity on the robot, as in Isaac Lab's FRANKA_PANDA_HIGH_PD_CFG and like the real Franka's
      # gravity compensation: with gravity and the stock gains (stiffness 80) the hand sagged about
      # 15 cm under a zero action.
      spawn=FRANKA_PANDA_CFG.spawn.replace(
        func=mdp.spawn_franka_with_pads, activate_contact_sensors=True,
        rigid_props=FRANKA_PANDA_CFG.spawn.rigid_props.replace(disable_gravity=True),
      ),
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
      time_constant=GRIP_TIME_CONSTANT,
    )
    self.observations.policy.finger_force = ObsTerm(
      func=mdp.finger_contact_force,
      params={"sensor_names": FINGER_SENSORS, "scale": 1.0 / GRIP_FORCE_MAX, "clip": 2.0},
    )
    self.scene.object = RigidObjectCfg(
      prim_path="{ENV_REGEX_NS}/Object",
      init_state=RigidObjectCfg.InitialStateCfg(pos=[0.5, 0.0, 0.05], rot=[1, 0, 0, 0]),
      spawn=sim_utils.SphereCfg(
        radius=BALL_RADIUS,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
          solver_position_iteration_count=16, solver_velocity_iteration_count=1,
          max_angular_velocity=1000.0, max_linear_velocity=1000.0, max_depenetration_velocity=5.0,
          angular_damping=BALL_ANGULAR_DAMPING,
        ),
        mass_props=sim_utils.MassPropertiesCfg(mass=0.2),  # default; overwritten per env at reset
        collision_props=sim_utils.CollisionPropertiesCfg(),
        # "min": the ball's friction sets the finger-ball friction (fingers must be at least as grippy).
        physics_material=sim_utils.RigidBodyMaterialCfg(
          static_friction=0.8, dynamic_friction=0.8, friction_combine_mode="min",
        ),
        visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=BALL_COLOR),
      ),
    )
    self.events.finger_friction = EventTerm(
      func=isaaclab_mdp.randomize_rigid_body_material,
      mode="startup",
      params={
        "asset_cfg": SceneEntityCfg("robot", body_names="panda_.*finger"),
        "static_friction_range": (FINGER_FRICTION, FINGER_FRICTION),
        "dynamic_friction_range": (FINGER_FRICTION, FINGER_FRICTION),
        "restitution_range": (0.0, 0.0),
        "num_buckets": 1,
      },
    )
    self.events.hidden_props = EventTerm(func=mdp.apply_hidden_props, mode="reset", params={"stage_cfg": self.stage_cfg()})
    self.observations.privileged = PrivilegedCfg()

    sensors = {"sensor_names": FINGER_SENSORS}
    self.terminations.slip = DoneTerm(
      func=mdp.ball_slip,
      params={**sensors, "contact_force": CONTACT_FORCE, "slip_distance": SLIP_DISTANCE,
              "lift_height": LIFT_HEIGHT, "drop_height": DROP_HEIGHT},
    )
    self.terminations.ball_break = DoneTerm(
      func=mdp.ball_break, params={**sensors, "break_force": getattr(self.stage_cfg(), "break_force", float("inf"))},
    )
    step_dt = self.sim.dt * self.decimation
    self.terminations.success = DoneTerm(
      func=mdp.ball_success,
      params={**sensors, "contact_force": CONTACT_FORCE, "height": SUCCESS_HEIGHT,
              "hold_steps": round(SUCCESS_HOLD_S / step_dt)},
    )
    # The stock reaching term (tanh kernel, std 0.1 m) is ~0 beyond 25 cm, and the hand starts ~45 cm from
    # the ball: in failed pilot runs it stayed at 1e-4 and whether a run found the ball was luck. Same
    # term with a 0.3 m kernel, so moving toward the ball pays from the first step.
    self.rewards.reaching_object_coarse = copy.deepcopy(self.rewards.reaching_object)
    self.rewards.reaching_object_coarse.params["std"] = 0.3
    # Shaping between reaching and lifting: with force control, random actions rarely hold a grip, and
    # pilot runs plateaued hovering over the ball. Per second gripped (lifting earns 15 per second).
    self.rewards.grasp = RewTerm(
      func=mdp.ball_grasped, params={**sensors, "contact_force": CONTACT_FORCE}, weight=GRASP_REWARD,
    )
    # One-off rewards on these terminations, in episode-reward units: the reward manager multiplies by
    # the step dt. For scale, holding the ball lifted earns 15 per second.
    outcomes = {"success": SUCCESS_BONUS} | {t: -c * SUCCESS_BONUS for t, c in self.failure_costs().items()}
    for term, value in outcomes.items():
      setattr(self.rewards, f"{term}_outcome", RewTerm(
        func=isaaclab_mdp.is_terminated_term, params={"term_keys": term}, weight=value / step_dt,
      ))

  def failure_costs(self) -> dict[str, float]:
    """Failure cost per termination, in units of the success bonus (c_f in docs/probe_model.md)."""
    return {"slip": 0.2}  # Stage A: mild; fragile balls never occur


@configclass
class BallLiftStageBEnvCfg(BallLiftStageAEnvCfg):
  def stage_cfg(self) -> StageACfg | StageBCfg:
    return StageBCfg()

  def failure_costs(self) -> dict[str, float]:
    # c_f = 1 is the default for G1; M3 sweeps it.
    return {"slip": 1.0, "ball_break": 1.0}
