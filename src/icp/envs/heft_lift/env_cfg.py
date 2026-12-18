"""Task A, heft lift: the Franka's hand starts open around a cube of hidden mass and fragility; lift it.

One attempt = one Isaac Lab episode. The hand never has to reach or grasp from afar: it starts with the
fingertip point at the resting cube's centre, gripper straight down, fingers open. The policy has two
actions: the fingertip point's vertical speed (x, y and orientation held by IK) and the grip force
(log-spaced 0.5-20 N per finger, always closing).

Hidden properties are Stage B's (icp.envs.ball_lift.hidden): heavy (1 kg, needs about 10 N per finger
to lift) or fragile (0.1 kg, broken above 3 N), 50/50. No single grip force lifts both.

Rewards, in units of the success bonus (SUCCESS_BONUS):
- success: +1 once; ends the attempt.
- lift shaping: potential-based, LIFT_REWARD times the change in lift progress (resting 0, success
  height 1); its total over an attempt is at most LIFT_REWARD, so ending the attempt by succeeding always
  pays. A first version paid LIFT_REWARD = 0.1 per second held: random exploration earned ~1e-4 of it,
  squeeze damage dominated and both oracle and robust learned to keep the gripper open by iteration 8.
- squeeze damage on fragile cubes: grows linearly with finger force above SOFT_FORCE, before the cube
  breaks at BREAK_FORCE, so gentleness has a gradient; a broken cube earns no lift reward and cannot
  succeed (the attempt then runs to its time limit).
- slip of the cube in the grasp: ends the attempt, no cost (SLIP_DISTANCE).
- drop of a lifted cube: DROP_COST once.
- time: TIME_COST per second, the price of probing.
Weights are value / step_dt or value per second: the reward manager multiplies by step_dt.
"""

from isaaclab.envs import mdp as isaaclab_mdp
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.utils import configclass
from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG
from isaaclab_tasks.manager_based.manipulation.lift.config.franka.ik_rel_env_cfg import FrankaCubeLiftEnvCfg

from icp.envs.ball_lift import mdp as ball_mdp
from icp.envs.ball_lift.env_cfg import FINGER_DAMPING, FINGER_SENSORS, GRIP_FORCE_MAX
from icp.envs.ball_lift.hidden import StageBCfg

from . import mdp

# Start pose (modal_apps/heft_start_pose.py): fingertip point at (0.5, 0, 0.021) in the robot root frame,
# the resting cube's centre; gripper straight down; fingers open (0.04 m each), closing along world y.
START_JOINT_POS = {
  "panda_joint1": 0.0, "panda_joint2": 0.4867, "panda_joint3": 0.0, "panda_joint4": -2.3622,
  "panda_joint5": 0.0, "panda_joint6": 2.8489, "panda_joint7": 0.7854, "panda_finger_joint.*": 0.04,
}
CUBE_POS = (0.5, 0.0, 0.0215)  # m, env frame; the cube spawns resting (centre 0.021 at rest)
REST_HEIGHT = 0.021  # m above the env origin
TCP_OFFSET = 0.1034  # m, fingertip point below panda_hand (the stock ee_frame offset)

GRIP_FORCE_MIN = 0.5  # N per finger at grip action -1; +1 is GRIP_FORCE_MAX (20 N)
ATTEMPT_S = 3.0  # attempt time limit; the scripted check (modal_apps/heft_check.py) sizes it
CONTACT_FORCE = 0.2  # N, a finger counts as touching the cube above this
SOFT_FORCE = 2.0  # N, squeeze damage on fragile cubes starts here
BREAK_FORCE = StageBCfg().break_force  # 3 N
LIFT_HEIGHT = 0.04  # m: a cube above this was lifted (drop detection)
DROP_HEIGHT = 0.03  # m
SUCCESS_HEIGHT = 0.08  # m, cube centre
SUCCESS_HOLD_S = 0.3
# Slip: while both fingers touch the cube, it sinks more than SLIP_DISTANCE relative to the fingertip
# point. A slip ends the attempt with no penalty beyond the lost chance of success. Strict on purpose:
# lifting gently and squeezing harder once the cube stays behind (which solves a single attempt for
# either type) then fails on heavy cubes, so carrying what an attempt revealed to the next one pays.
SLIP_DISTANCE = 0.003  # m

SUCCESS_BONUS = 10.0
LIFT_REWARD = 0.5  # in bonus units, over the full lift
DAMAGE_RATE = 0.2  # per second per SOFT_FORCE of excess force, in bonus units
DROP_COST = 0.5  # in bonus units
TIME_COST = 0.05  # per second, in bonus units


@configclass
class PolicyCfg(ObsGroup):
  tcp_height = ObsTerm(func=mdp.tcp_height)
  object_rel_tcp = ObsTerm(func=mdp.object_rel_tcp)
  finger_pos = ObsTerm(func=isaaclab_mdp.joint_pos, params={"asset_cfg": SceneEntityCfg("robot", joint_names=["panda_finger.*"])})
  finger_force = ObsTerm(
    func=ball_mdp.finger_contact_force,
    params={"sensor_names": FINGER_SENSORS, "scale": 1.0 / GRIP_FORCE_MAX, "clip": 2.0},
  )
  wrist_wrench = ObsTerm(
    func=mdp.wrist_wrench,
    params={"force_scale": 0.1, "torque_scale": 1.0, "hand_cfg": SceneEntityCfg("robot", body_names="panda_hand")},
  )
  actions = ObsTerm(func=isaaclab_mdp.last_action)

  def __post_init__(self):
    self.enable_corruption = False
    self.concatenate_terms = True


@configclass
class PrivilegedCfg(ObsGroup):
  hidden = ObsTerm(func=ball_mdp.hidden_props)

  def __post_init__(self):
    self.enable_corruption = False
    self.concatenate_terms = True


@configclass
class HeftLiftEnvCfg(FrankaCubeLiftEnvCfg):
  def __post_init__(self):
    super().__post_init__()
    self.episode_length_s = ATTEMPT_S
    step_dt = self.sim.dt * self.decimation

    # Robot: stock stiff-PD IK Franka (no gravity), start pose around the cube, force-controlled fingers.
    robot = FRANKA_PANDA_HIGH_PD_CFG
    self.scene.robot = robot.replace(
      prim_path="{ENV_REGEX_NS}/Robot",
      spawn=robot.spawn.replace(activate_contact_sensors=True),
      init_state=robot.init_state.replace(joint_pos=START_JOINT_POS),
      actuators={
        **robot.actuators,
        "panda_hand": ImplicitActuatorCfg(
          joint_names_expr=["panda_finger_joint.*"], stiffness=0.0, damping=FINGER_DAMPING,
          effort_limit_sim=GRIP_FORCE_MAX,
        ),
      },
    )
    for side in ("left", "right"):
      setattr(self.scene, f"{side}_finger_contact", ContactSensorCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/panda_{side}finger", filter_prim_paths_expr=["{ENV_REGEX_NS}/Object"],
      ))
    self.scene.object.init_state.pos = CUBE_POS

    self.actions.arm_action = mdp.VerticalIKActionCfg(
      asset_name="robot", joint_names=["panda_joint.*"], body_name="panda_hand",
      controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
      body_offset=mdp.VerticalIKActionCfg.OffsetCfg(pos=(0.0, 0.0, TCP_OFFSET)),
      scale=0.01,  # m per env step at action 1: 0.5 m/s
      start_pos=(CUBE_POS[0], CUBE_POS[1], REST_HEIGHT),
    )
    self.actions.gripper_action = mdp.LogGripForceActionCfg(
      asset_name="robot", joint_names=["panda_finger.*"], f_min=GRIP_FORCE_MIN, f_max=GRIP_FORCE_MAX,
    )

    self.commands.object_pose = None
    self.observations.policy = PolicyCfg()
    self.observations.privileged = PrivilegedCfg()

    self.events.reset_object_position.params["pose_range"] = {}  # the cube always starts in the hand
    self.events.hidden_props = EventTerm(func=ball_mdp.apply_hidden_props, mode="reset", params={"stage_cfg": StageBCfg()})

    self.curriculum.action_rate = None
    self.curriculum.joint_vel = None

    self.terminations.success = DoneTerm(
      func=mdp.heft_outcomes,
      params={"sensor_names": FINGER_SENSORS, "contact_force": CONTACT_FORCE, "break_force": BREAK_FORCE,
              "lift_height": LIFT_HEIGHT, "drop_height": DROP_HEIGHT, "success_height": SUCCESS_HEIGHT,
              "hold_steps": round(SUCCESS_HOLD_S / step_dt), "slip_distance": SLIP_DISTANCE},
    )
    self.terminations.slip = DoneTerm(func=mdp.slip)  # after `success`, which computes the slip flag

    for name in ("reaching_object", "lifting_object", "object_goal_tracking", "object_goal_tracking_fine_grained",
                 "joint_vel"):
      setattr(self.rewards, name, None)
    b = SUCCESS_BONUS
    self.rewards.success = RewTerm(func=isaaclab_mdp.is_terminated_term, params={"term_keys": "success"}, weight=b / step_dt)
    self.rewards.lift_shaping = RewTerm(
      func=mdp.lift_shaping, params={"rest_height": REST_HEIGHT, "success_height": SUCCESS_HEIGHT}, weight=LIFT_REWARD * b,
    )
    self.rewards.squeeze_damage = RewTerm(
      func=mdp.squeeze_damage, params={"sensor_names": FINGER_SENSORS, "soft_force": SOFT_FORCE}, weight=-DAMAGE_RATE * b,
    )
    self.rewards.drop = RewTerm(func=mdp.drop, weight=-DROP_COST * b / step_dt)
    self.rewards.time = RewTerm(func=isaaclab_mdp.is_alive, weight=-TIME_COST * b)
