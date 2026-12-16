"""Franka ball-lift env: Isaac Lab's Franka cube-lift task with the cube replaced by a ball whose
mass, friction and fragility are hidden per env (sampled at every reset).

The `policy` observation group is the stock one and never sees the hidden properties; the
`privileged` group holds them for the oracle and RMA-style learners. Every ball looks the same.
The stock binary gripper is kept here; LAT-60 replaces it with grip-force control.
"""

import isaaclab.envs.mdp as isaaclab_mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import RigidObjectCfg
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils import configclass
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


@configclass
class BallLiftStageBEnvCfg(BallLiftStageAEnvCfg):
  def stage_cfg(self) -> StageACfg | StageBCfg:
    return StageBCfg()
