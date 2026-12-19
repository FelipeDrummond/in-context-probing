"""Box with hidden contents: a closed shell and an internal mass on one prismatic joint along y.

The joint's stiffness, damping and limits are set per env at reset (mdp.apply_contents), so one asset
covers every contents type. The internal mass has no collider: it is inertia only, and the joint
limits are the walls it hits. Written as USD text with pxr, once per process; import inside Isaac Sim.
"""

import os
import tempfile

# Contents and transfer run along y, the axis the fingers close on: loads there press into a pad. Along
# x they twisted the box about the pinch axis, which only pad friction resists.
BOX_SIZE = (0.06, 0.06, 0.24)  # m, x, y (between the fingers, contents axis), z
SHELL_MASS = 0.3  # kg
CONTENTS_DEFAULT_MASS = 0.5  # kg, overwritten per env
SHELL_FRICTION = 1.0
JOINT = "contents_joint"
CONTENTS_BODY = "contents"
SHELL_BODY = "shell"


def box_usd_path() -> str:
  path = os.path.join(tempfile.gettempdir(), "icp_box_contents_v2.usda")
  if not os.path.exists(path):
    _write(path)
  return path


def _write(path: str) -> None:
  from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

  stage = Usd.Stage.CreateNew(path)
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
  UsdGeom.SetStageMetersPerUnit(stage, 1.0)
  root = UsdGeom.Xform.Define(stage, "/Box")
  stage.SetDefaultPrim(root.GetPrim())
  UsdPhysics.ArticulationRootAPI.Apply(root.GetPrim())

  shell = UsdGeom.Xform.Define(stage, f"/Box/{SHELL_BODY}")
  UsdPhysics.RigidBodyAPI.Apply(shell.GetPrim())
  UsdPhysics.MassAPI.Apply(shell.GetPrim()).CreateMassAttr(SHELL_MASS)
  geom = UsdGeom.Cube.Define(stage, f"/Box/{SHELL_BODY}/geom")
  geom.CreateSizeAttr(1.0)
  geom.AddScaleOp().Set(Gf.Vec3f(*BOX_SIZE))
  UsdPhysics.CollisionAPI.Apply(geom.GetPrim())
  mat = UsdShade.Material.Define(stage, "/Box/physics_material")
  mat_api = UsdPhysics.MaterialAPI.Apply(mat.GetPrim())
  mat_api.CreateStaticFrictionAttr(SHELL_FRICTION)
  mat_api.CreateDynamicFrictionAttr(SHELL_FRICTION)
  mat_api.CreateRestitutionAttr(0.0)
  UsdShade.MaterialBindingAPI.Apply(geom.GetPrim()).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")

  contents = UsdGeom.Xform.Define(stage, f"/Box/{CONTENTS_BODY}")
  UsdPhysics.RigidBodyAPI.Apply(contents.GetPrim())
  mass_api = UsdPhysics.MassAPI.Apply(contents.GetPrim())
  mass_api.CreateMassAttr(CONTENTS_DEFAULT_MASS)
  mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(2e-4, 2e-4, 2e-4))
  mass_api.CreateCenterOfMassAttr(Gf.Vec3f(0.0, 0.0, 0.0))

  joint = UsdPhysics.PrismaticJoint.Define(stage, f"/Box/{JOINT}")
  joint.CreateBody0Rel().SetTargets([Sdf.Path(f"/Box/{SHELL_BODY}")])
  joint.CreateBody1Rel().SetTargets([Sdf.Path(f"/Box/{CONTENTS_BODY}")])
  joint.CreateAxisAttr("Y")
  joint.CreateLowerLimitAttr(-0.04)
  joint.CreateUpperLimitAttr(0.04)
  joint.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, 0.0))
  joint.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
  drive = UsdPhysics.DriveAPI.Apply(joint.GetPrim(), "linear")
  drive.CreateTypeAttr("force")
  drive.CreateStiffnessAttr(0.0)
  drive.CreateDampingAttr(0.0)
  stage.GetRootLayer().Save()
