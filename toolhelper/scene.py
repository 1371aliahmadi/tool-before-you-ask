"""Builds the MuJoCo scene: table, Franka arm, holder with 4 tools, 4 parts, and a hand."""
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).parents[1]
PANDA = ROOT / "third_party/mujoco_menagerie/franka_emika_panda/panda.xml"

TOOLS = ["screwdriver", "wrench", "hex_key", "brush"]
COLORS = [[0.85, 0.25, 0.2, 1], [0.2, 0.45, 0.8, 1], [0.95, 0.7, 0.15, 1], [0.25, 0.65, 0.35, 1]]
SLOTS = np.array([[0.42, y] for y in (-0.24, -0.08, 0.08, 0.24)])     # tool i belongs to part i
GRIP_Z = 0.15               # height of the grip point when the tool stands in the holder
LIFT = 0.10                 # tools are lifted this much before moving sideways
TOOL_LENGTH = 0.13          # from grip point to the lower end
HANDOVER = np.array([0.58, 0.0, 0.25])
HOME = np.array([0.42, 0.0, 0.38])
HOLDER_SIZE = np.array([0.08, 0.56, 0.08])


def _add_tool(spec, i):
    body = spec.worldbody.add_body(name=TOOLS[i], pos=[*SLOTS[i], GRIP_Z])
    body.add_freejoint(name=f"free_{TOOLS[i]}")
    kw = dict(rgba=COLORS[i], contype=0, conaffinity=0)
    box, cyl = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER
    steel = dict(rgba=[0.7, 0.72, 0.75, 1], contype=0, conaffinity=0)
    if i == 0:      # screwdriver: thick handle, thin shaft
        body.add_geom(type=cyl, size=[0.014, 0.035, 0], pos=[0, 0, -0.01], mass=0.06, **kw)
        body.add_geom(type=cyl, size=[0.004, 0.0425, 0], pos=[0, 0, -0.0875], mass=0.04, **steel)
    elif i == 1:    # wrench: flat bar, wide jaw on top
        body.add_geom(type=box, size=[0.010, 0.004, 0.0775], pos=[0, 0, -0.0525], mass=0.10, **kw)
        body.add_geom(type=box, size=[0.019, 0.006, 0.012], pos=[0, 0, 0.013], mass=0.05, **kw)
    elif i == 2:    # hex key: thin rod with a short bent arm
        body.add_geom(type=cyl, size=[0.006, 0.0775, 0], pos=[0, 0, -0.0525], mass=0.05, **kw)
        body.add_geom(type=box, size=[0.022, 0.006, 0.006], pos=[0.018, 0, 0.019], mass=0.02, **kw)
    else:           # brush: block handle, narrow neck
        body.add_geom(type=box, size=[0.012, 0.012, 0.035], pos=[0, 0, -0.01], mass=0.05, **kw)
        body.add_geom(type=box, size=[0.006, 0.006, 0.0425], pos=[0, 0, -0.0875], mass=0.03, **kw)


def build(holder_stl=None):
    spec = mujoco.MjSpec.from_file(str(PANDA))
    for k in list(spec.keys):
        spec.delete(k)
    spec.option.timestep = 0.001
    for a in spec.actuators:            # joints 1-7: replace the position servos by plain torque motors
        n = int(a.name[-1])
        if n <= 7:
            a.set_to_motor()
            lim = 87.0 if n <= 4 else 12.0
            a.ctrlrange, a.forcerange = [-lim, lim], [-lim, lim]
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
    w = spec.worldbody
    G = mujoco.mjtGeom
    w.add_light(pos=[0.6, -0.6, 2.2], dir=[0, 0.2, -1], diffuse=[0.5, 0.5, 0.5], specular=[0.1, 0.1, 0.1])
    w.add_light(pos=[0.4, 1.0, 1.8], dir=[0, -0.5, -1], diffuse=[0.25, 0.25, 0.25], specular=[0, 0, 0], castshadow=False)
    spec.visual.headlight.ambient = [0.25, 0.25, 0.25]
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_FLAT,
                     rgb1=[0.93, 0.94, 0.95], rgb2=[0.93, 0.94, 0.95], width=64, height=64)
    w.add_geom(name="table", type=G.mjGEOM_BOX, size=[0.75, 0.6, 0.02], pos=[0.6, 0, -0.02], rgba=[0.82, 0.78, 0.72, 1])
    # the robot collides with this box; the CAD mesh (if given) is only drawn
    seen = holder_stl is None
    w.add_geom(name="holder", type=G.mjGEOM_BOX, size=HOLDER_SIZE / 2, pos=[SLOTS[0, 0], 0, HOLDER_SIZE[2] / 2],
               rgba=[0.35, 0.37, 0.4, 1 if seen else 0], group=0 if seen else 3)
    if not seen:
        spec.add_mesh(name="holder_cad", file=str(Path(holder_stl).resolve()), scale=[0.001] * 3,
                      inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
        w.add_geom(name="holder_cad", type=G.mjGEOM_MESH, meshname="holder_cad", pos=[SLOTS[0, 0], 0, 0],
                   rgba=[0.35, 0.37, 0.4, 1], contype=0, conaffinity=0)
    for i in range(4):
        _add_tool(spec, i)
        part = w.add_body(name=f"part{i}", mocap=True, pos=[0.85, 0.15 * i - 0.225, 0.015])
        part.add_geom(type=G.mjGEOM_BOX, size=[0.02, 0.02, 0.015], rgba=COLORS[i], contype=0, conaffinity=0)
        for parent in ("world", "hand"):        # "grip": the tool is fixed to the holder or to the gripper
            e = spec.add_equality(name=f"{parent}_{TOOLS[i]}", type=mujoco.mjtEq.mjEQ_WELD,
                                  objtype=mujoco.mjtObj.mjOBJ_BODY, name1=parent, name2=TOOLS[i])
            e.active = parent == "world"
            e.solref = [0.005, 1]
    hand = w.add_body(name="human_hand", mocap=True, pos=[1.22, 0, 0.05])
    skin = dict(rgba=[0.87, 0.67, 0.55, 1])
    hand.add_geom(name="human_hand", type=G.mjGEOM_ELLIPSOID, size=[0.05, 0.04, 0.018], **skin)
    for k, y in enumerate((-0.024, -0.008, 0.008, 0.024)):
        hand.add_geom(type=G.mjGEOM_CAPSULE, size=[0.007, 0, 0], fromto=[-0.035, y, 0, -0.085, y * 1.2, -0.01],
                      contype=0, conaffinity=0, **skin)
    hand.add_geom(type=G.mjGEOM_CAPSULE, size=[0.03, 0, 0], fromto=[0.06, 0, 0, 0.35, 0, 0.05], contype=0,
                  conaffinity=0, rgba=[0.3, 0.4, 0.55, 1])
    _add_camera(w, "view", np.array([1.55, -1.15, 0.95]), np.array([0.55, 0, 0.12]), 42)
    _add_camera(w, "tools", np.array([0.85, 0, 0.70]), np.array([0.42, 0, 0.12]), 48)      # RGB-D camera
    return spec


def _add_camera(w, name, pos, target, fovy):
    f = (target - pos) / np.linalg.norm(target - pos)
    r = np.cross(f, [0, 0, 1]); r /= np.linalg.norm(r)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.stack([r, np.cross(r, f), -f], 1).reshape(-1))
    w.add_camera(name=name, pos=pos, fovy=fovy, quat=q)


def place_tools(model, data, xy):
    """Put the tools at xy (4, 2) and move the holder with them. Tools may stand in any slot order."""
    for t, p in zip(TOOLS, xy):
        adr = model.joint(f"free_{t}").qposadr[0]
        data.qpos[adr:adr + 7] = [*p, GRIP_Z, 1, 0, 0, 0]
    for name in ("holder", "holder_cad"):
        if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name) >= 0:
            model.geom(name).pos[:2] = np.mean(xy, 0)       # holder is symmetric around its middle
