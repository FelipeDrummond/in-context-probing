"""Bisection from Isaac Lab's stock Franka cube lift to the ball-lift env, one group of changes per rung.

Pilots of the full env learned unreliably even for the oracle. Each rung adds one group, copied from
the real env config so the rungs cannot drift from it:
  R0  stock cube lift, untouched
  R1  + ball, finger pads, ready start pose, robot gravity off, finger friction (stock binary gripper)
      R1a: R0 + ball only; R1b: R0 + the robot changes and finger friction only (cube kept)
  R2  + force-controlled gripper (unfiltered), finger contact sensors, finger-force observation
  R3  + Stage B hidden properties and the privileged observation (train as oracle)
Not in any rung (the step from R3 to the env): curriculum removal, slip/break/success terminations,
grasp, coarse-reach and outcome rewards, grip filter.
"""

from isaaclab.utils import configclass
from isaaclab_assets.robots.franka import FRANKA_PANDA_CFG
from isaaclab_tasks.manager_based.manipulation.lift.config.franka.joint_pos_env_cfg import FrankaCubeLiftEnvCfg

from . import mdp
from .env_cfg import BallLiftStageBEnvCfg


@configclass
class BisectR0EnvCfg(FrankaCubeLiftEnvCfg):
  pass


@configclass
class BisectR1EnvCfg(FrankaCubeLiftEnvCfg):
  def __post_init__(self):
    super().__post_init__()
    full = BallLiftStageBEnvCfg()
    self.scene.robot = full.scene.robot.replace(actuators=FRANKA_PANDA_CFG.actuators)  # stock finger PD
    self.scene.object = full.scene.object
    self.events.finger_friction = full.events.finger_friction


@configclass
class BisectR1aEnvCfg(FrankaCubeLiftEnvCfg):
  def __post_init__(self):
    super().__post_init__()
    self.scene.object = BallLiftStageBEnvCfg().scene.object


@configclass
class BisectR1bEnvCfg(FrankaCubeLiftEnvCfg):
  def __post_init__(self):
    super().__post_init__()
    full = BallLiftStageBEnvCfg()
    self.scene.robot = full.scene.robot.replace(actuators=FRANKA_PANDA_CFG.actuators)
    self.events.finger_friction = full.events.finger_friction


@configclass
class BisectR2EnvCfg(BisectR1EnvCfg):
  def __post_init__(self):
    super().__post_init__()
    full = BallLiftStageBEnvCfg()
    self.scene.robot = full.scene.robot
    self.scene.left_finger_contact = full.scene.left_finger_contact
    self.scene.right_finger_contact = full.scene.right_finger_contact
    self.actions.gripper_action = full.actions.gripper_action.replace(time_constant=0.0)
    assert isinstance(self.actions.gripper_action, mdp.GripForceActionCfg)
    self.observations.policy.finger_force = full.observations.policy.finger_force


@configclass
class BisectR3EnvCfg(BisectR2EnvCfg):
  def __post_init__(self):
    super().__post_init__()
    full = BallLiftStageBEnvCfg()
    self.events.hidden_props = full.events.hidden_props
    self.observations.privileged = full.observations.privileged


# Cube track (after R1a/R1b showed both the ball and the robot changes stop learning): stock task,
# stock robot (stock pose, gravity on, no pads), stock cube; only what the experiment needs is added.
def _stock_robot_with_force_gripper():
  full = BallLiftStageBEnvCfg()
  return FRANKA_PANDA_CFG.replace(
    prim_path="{ENV_REGEX_NS}/Robot",
    spawn=FRANKA_PANDA_CFG.spawn.replace(activate_contact_sensors=True),
    actuators={**FRANKA_PANDA_CFG.actuators, "panda_hand": full.scene.robot.actuators["panda_hand"]},
  )


@configclass
class BisectR2cEnvCfg(FrankaCubeLiftEnvCfg):
  """R0 + force-controlled gripper (unfiltered), finger contact sensors, finger-force observation."""

  def __post_init__(self):
    super().__post_init__()
    full = BallLiftStageBEnvCfg()
    self.scene.robot = _stock_robot_with_force_gripper()
    self.scene.left_finger_contact = full.scene.left_finger_contact
    self.scene.right_finger_contact = full.scene.right_finger_contact
    self.actions.gripper_action = full.actions.gripper_action.replace(time_constant=0.0)
    self.observations.policy.finger_force = full.observations.policy.finger_force


@configclass
class BisectR3cEnvCfg(BisectR2cEnvCfg):
  """R2c + Stage B hidden properties on the cube and the privileged observation (train as oracle)."""

  def __post_init__(self):
    super().__post_init__()
    full = BallLiftStageBEnvCfg()
    self.events.hidden_props = full.events.hidden_props
    self.observations.privileged = full.observations.privileged
