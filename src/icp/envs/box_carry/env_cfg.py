"""Task B, box carry (draft spec: docs/box_carry.md): carry a grasped box with hidden contents and set it down.

The Franka starts holding a closed box (6 x 6 x 24 cm) above the table by its top 4 cm, gripper
straight down. Actions: velocity of the fingertip point (x, y, z; orientation held by
IK) and a latched release. Goal: the box standing upright on the target spot, released, still upright
HOLD_S later. Hidden contents (mdp.ContentsCfg): rigid, loose mass or oscillator, with random mass.

Rewards, in units of the success bonus: success +1; potential-based placing shaping, at most
PLACE_REWARD per episode; time TIME_COST per second; the stock action-rate penalty. A tipped box ends
the episode with no extra cost.
"""

from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.controllers.differential_ik_cfg import DifferentialIKControllerCfg
from isaaclab.envs import mdp as isaaclab_mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.sensors import ContactSensorCfg
from isaaclab.sim import UsdFileCfg
from isaaclab.utils import configclass
from isaaclab_assets.robots.franka import FRANKA_PANDA_HIGH_PD_CFG
from isaaclab_tasks.manager_based.manipulation.lift.config.franka.ik_rel_env_cfg import FrankaCubeLiftEnvCfg

from icp.envs.ball_lift import mdp as ball_mdp
from icp.envs.ball_lift.env_cfg import FINGER_DAMPING, FINGER_SENSORS
from icp.envs.heft_lift import mdp as heft_mdp
from icp.envs.heft_lift.env_cfg import TCP_OFFSET

from . import mdp
from .asset import BOX_SIZE, JOINT, SHELL_BODY, box_usd_path

# Start pose (modal_apps/heft_start_pose.py --x 0.4 --z 0.25): fingertip point at (0.4, 0, 0.25),
# gripper straight down, fingers along world y, 3 cm open each (the box is 6 cm wide).
START_TCP = (0.4, 0.0, 0.25)
# The fingers grasp the top of the box: its centre is GRASP_DEPTH below the fingertip point, its top
# 4 cm above (a box centred on the fingertip point overlapped the palm and was pushed out at reset).
GRASP_DEPTH = 0.08
START_BOX = (START_TCP[0], START_TCP[1], START_TCP[2] - GRASP_DEPTH)
START_JOINT_POS = {
  "panda_joint1": 0.0, "panda_joint2": -0.3394, "panda_joint3": 0.0, "panda_joint4": -2.6556,
  "panda_joint5": 0.0, "panda_joint6": 2.3162, "panda_joint7": 0.7854, "panda_finger_joint.*": BOX_SIZE[1] / 2,
}
TABLE_Z = 0.0  # m, table top above the env origin
REST_Z = TABLE_Z + BOX_SIZE[2] / 2  # box centre when standing on the table
TARGET = (0.4, 0.2, REST_Z)  # where the box centre rests when placed on the target spot
START_DISTANCE = ((TARGET[1] - START_BOX[1]) ** 2 + (START_BOX[2] - REST_Z) ** 2) ** 0.5

GRIP_FORCE = 20.0  # N per finger
EPISODE_S = 6.0
PLACE_TOL = 0.03  # m
UPRIGHT_DEG = 10.0
TIPPED_DEG = 30.0
HOLD_S = 0.5

SUCCESS_BONUS = 10.0
PLACE_REWARD = 0.5  # bonus units, over the full transfer
TIME_COST = 0.05  # bonus units per second


@configclass
class PolicyCfg(ObsGroup):
  tcp_pos = ObsTerm(func=mdp.tcp_pos)
  box_rel_tcp = ObsTerm(func=mdp.box_rel_tcp)
  box_up = ObsTerm(func=mdp.box_up)
  finger_pos = ObsTerm(func=isaaclab_mdp.joint_pos, params={"asset_cfg": SceneEntityCfg("robot", joint_names=["panda_finger.*"])})
  finger_force = ObsTerm(
    func=ball_mdp.finger_contact_force,
    params={"sensor_names": FINGER_SENSORS, "scale": 1.0 / GRIP_FORCE, "clip": 2.0},
  )
  wrist_wrench = ObsTerm(
    func=heft_mdp.wrist_wrench,
    params={"force_scale": 0.1, "torque_scale": 1.0, "hand_cfg": SceneEntityCfg("robot", body_names="panda_hand")},
  )
  released = ObsTerm(func=mdp.released)
  actions = ObsTerm(func=isaaclab_mdp.last_action)

  def __post_init__(self):
    self.enable_corruption = False
    self.concatenate_terms = True


@configclass
class PrivilegedCfg(ObsGroup):
  contents = ObsTerm(func=mdp.contents_obs)

  def __post_init__(self):
    self.enable_corruption = False
    self.concatenate_terms = True


@configclass
class BoxCarryEnvCfg(FrankaCubeLiftEnvCfg):
  def __post_init__(self):
    super().__post_init__()
    self.episode_length_s = EPISODE_S
    step_dt = self.sim.dt * self.decimation

    robot = FRANKA_PANDA_HIGH_PD_CFG
    self.scene.robot = robot.replace(
      prim_path="{ENV_REGEX_NS}/Robot",
      spawn=robot.spawn.replace(activate_contact_sensors=True),
      init_state=robot.init_state.replace(joint_pos=START_JOINT_POS),
      actuators={
        **robot.actuators,
        "panda_hand": ImplicitActuatorCfg(
          joint_names_expr=["panda_finger_joint.*"], stiffness=0.0, damping=FINGER_DAMPING, effort_limit_sim=GRIP_FORCE,
        ),
      },
    )
    self.scene.object = ArticulationCfg(
      prim_path="{ENV_REGEX_NS}/Object",
      spawn=UsdFileCfg(usd_path=box_usd_path(), activate_contact_sensors=True),
      init_state=ArticulationCfg.InitialStateCfg(pos=START_BOX, joint_pos={JOINT: 0.0}),
      actuators={"contents": ImplicitActuatorCfg(joint_names_expr=[JOINT], stiffness=0.0, damping=0.0)},
    )
    for side in ("left", "right"):
      setattr(self.scene, f"{side}_finger_contact", ContactSensorCfg(
        prim_path=f"{{ENV_REGEX_NS}}/Robot/panda_{side}finger",
        filter_prim_paths_expr=[f"{{ENV_REGEX_NS}}/Object/{SHELL_BODY}"],
      ))

    self.actions.arm_action = mdp.PositionIKActionCfg(
      asset_name="robot", joint_names=["panda_joint.*"], body_name="panda_hand",
      controller=DifferentialIKControllerCfg(command_type="pose", use_relative_mode=False, ik_method="dls"),
      body_offset=mdp.PositionIKActionCfg.OffsetCfg(pos=(0.0, 0.0, TCP_OFFSET)),
      scale=0.01,  # m per env step at action 1: 0.5 m/s
      start_pos=START_TCP, pos_min=(0.3, -0.1, 0.10), pos_max=(0.5, 0.3, 0.35),
    )
    self.actions.gripper_action = mdp.ReleaseActionCfg(
      asset_name="robot", joint_names=["panda_finger.*"], grip_force=GRIP_FORCE,
    )

    self.commands.object_pose = None
    self.observations.policy = PolicyCfg()
    self.observations.privileged = PrivilegedCfg()

    self.events.reset_object_position = None  # the box starts in the hand (init_state)
    self.events.contents = EventTerm(func=mdp.apply_contents, mode="reset", params={"contents_cfg": mdp.ContentsCfg()})

    self.curriculum.action_rate = None
    self.curriculum.joint_vel = None

    self.terminations.success = DoneTerm(
      func=mdp.box_outcomes,
      params={"target": TARGET, "place_tol": PLACE_TOL, "upright_deg": UPRIGHT_DEG, "tipped_deg": TIPPED_DEG,
              "hold_steps": round(HOLD_S / step_dt)},
    )
    self.terminations.tipped = DoneTerm(func=mdp.tipped)  # after `success`, which computes the flag

    for name in ("reaching_object", "lifting_object", "object_goal_tracking", "object_goal_tracking_fine_grained",
                 "joint_vel"):
      setattr(self.rewards, name, None)
    b = SUCCESS_BONUS
    self.rewards.success = RewTerm(func=isaaclab_mdp.is_terminated_term, params={"term_keys": "success"}, weight=b / step_dt)
    self.rewards.place_shaping = RewTerm(
      func=mdp.place_shaping, params={"target": TARGET, "start_distance": START_DISTANCE}, weight=PLACE_REWARD * b,
    )
    self.rewards.time = RewTerm(func=isaaclab_mdp.is_alive, weight=-TIME_COST * b)
