"""Random scenes: a box to pick, a target pose on the table, and obstacles."""

from dataclasses import dataclass, field

import mujoco
import numpy as np

from . import ROOT
from .robot import rot_z


@dataclass
class Box:
    size: np.ndarray  # full edge lengths
    pos: np.ndarray   # centre
    yaw: float


@dataclass
class Scene:
    seed: int
    size: np.ndarray         # full edge lengths of the object
    mass: float
    object_pos: np.ndarray   # centre, standing on the table (z = 0)
    object_yaw: float
    target_pos: np.ndarray
    target_yaw: float
    obstacles: list[Box] = field(default_factory=list)

    @property
    def object_R(self):
        return rot_z(self.object_yaw)

    @property
    def target_R(self):
        return rot_z(self.target_yaw)


def footprints_overlap(a: Box, b: Box, gap=0.0):
    """Do two standing boxes come closer than `gap` in the table plane?

    Separating axis test for rectangles, with `a` enlarged by the gap."""
    Ra, Rb = rot_z(a.yaw)[:2, :2], rot_z(b.yaw)[:2, :2]
    ha, hb = a.size[:2] / 2 + gap, b.size[:2] / 2
    d = b.pos[:2] - a.pos[:2]
    for axis in np.hstack([Ra, Rb]).T:
        if abs(d @ axis) > ha @ np.abs(Ra.T @ axis) + hb @ np.abs(Rb.T @ axis):
            return False
    return True


def sample_scene(cfg: dict, seed: int, stage: int = 1) -> Scene:
    """Uniformly random object and target poses, plus obstacles from stage 2 on.

    Only geometry is checked here: footprints do not overlap, object and target lie in the
    workspace region. Nothing asks a planner whether the scene is solvable.
    """
    c, rng = cfg["scene"], np.random.default_rng(seed)
    if cfg["stages"][stage]["cluttered"]:
        return _sample_cluttered(c, rng, seed)
    size = np.array(cfg["object"]["size"])
    object_pos, object_yaw = _sample_pose(c, rng, size, c["yaw_range"])
    while True:
        target_pos, target_yaw = _sample_pose(c, rng, size, c["yaw_range"])
        if np.linalg.norm(target_pos - object_pos) >= c["min_object_target_distance"]:
            return Scene(seed, size, cfg["object"]["mass"], object_pos, object_yaw,
                         target_pos, target_yaw)


def _sample_pose(c, rng, size, yaw_range):
    xy = rng.uniform([c["x_range"][0], c["y_range"][0]], [c["x_range"][1], c["y_range"][1]])
    return np.array([*xy, size[2] / 2]), rng.uniform(*yaw_range)


def _sample_cluttered(c, rng, seed):
    k = c["cluttered"]
    while True:
        size = rng.uniform(k["object_size_min"], k["object_size_max"])
        obj = Box(size, *_sample_pose(c, rng, size, k["yaw_range"]))
        target = Box(size, *_sample_pose(c, rng, size, k["yaw_range"]))
        way = target.pos - obj.pos
        if np.linalg.norm(way) < k["min_object_target_distance"]:
            continue
        boxes = [obj, target]
        count = rng.integers(k["obstacle_count"][0], k["obstacle_count"][1] + 1)
        for _ in range(200):
            if len(boxes) == 2 + count:
                break
            osize = rng.uniform(k["obstacle_size_min"], k["obstacle_size_max"])
            if len(boxes) == 2:
                side = np.array([-way[1], way[0], 0]) / np.linalg.norm(way)
                pos = (obj.pos + rng.uniform(*k["between_fraction"]) * way
                       + rng.uniform(-1, 1) * k["between_shift"] * side)
            else:
                pos = np.array([rng.uniform(*k["obstacle_x_range"]),
                                rng.uniform(*k["obstacle_y_range"]), 0])
            pos[2] = osize[2] / 2
            box = Box(osize, pos, rng.uniform(-np.pi / 2, np.pi / 2))
            if not any(footprints_overlap(box, other, k["gap"]) for other in boxes):
                boxes.append(box)
        else:
            continue  # no room for the obstacles: draw a new scene
        mass = k["object_density"] * float(np.prod(size))
        return Scene(seed, size, mass, obj.pos, obj.yaw, target.pos, target.yaw, boxes[2:])


def build_model(scene: Scene, cfg: dict, margin: float = 0.0) -> mujoco.MjModel:
    """Add object, target marker and obstacles to the static scene and compile it.

    margin = 0 gives the model that is simulated. margin > 0 gives the planner's model, in
    which MuJoCo reports pairs with the table, the object or an obstacle as soon as they are
    closer than the margin, so that distances can be checked.

    In the planner's model these three are convex meshes with the 8 corners of the box, not
    box primitives. MuJoCo's special box-box routine is only reliable for touching boxes: in
    a test with separated boxes closer than the margin it missed 10 % of the pairs and
    over-estimated other distances by up to 7 mm. Meshes use the general convex algorithm,
    which finds all of them (tests/test_collision.py)."""
    spec = mujoco.MjSpec.from_file(str(ROOT / "models" / "scene.xml"))
    box, planning = mujoco.mjtGeom.mjGEOM_BOX, margin > 0

    def yaw_quat(yaw):
        return [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]

    def shape(name, half):
        if not planning:
            return {"type": box, "size": half}
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
        spec.add_mesh(name=f"{name}_box", uservert=(corners * half).ravel())
        return {"type": mujoco.mjtGeom.mjGEOM_MESH, "meshname": f"{name}_box", "margin": margin}

    if planning:
        table = spec.geom("table")
        for key, value in shape("table", np.array(table.size)).items():
            setattr(table, key, value)

    body = spec.worldbody.add_body(name="object", pos=scene.object_pos,
                                   quat=yaw_quat(scene.object_yaw))
    body.add_freejoint(name="object_free")
    # priority 1: contacts use friction and solref of the object, not a mix of both geoms.
    # condim 4 adds torsional friction, so the object resists turning between the pads.
    body.add_geom(name="object", mass=scene.mass, friction=cfg["object"]["friction"],
                  solref=cfg["object"]["solref"], priority=1, condim=4,
                  rgba=[0.85, 0.33, 0.18, 1], **shape("object", scene.size / 2))

    for i, o in enumerate(scene.obstacles):
        body = spec.worldbody.add_body(name=f"obstacle{i}", pos=o.pos, quat=yaw_quat(o.yaw))
        body.add_geom(name=f"obstacle{i}", rgba=[0.28, 0.42, 0.62, 1],
                      **shape(f"obstacle{i}", o.size / 2))

    marker = np.array([scene.size[0] / 2, scene.size[1] / 2, 0.0005])
    spec.worldbody.add_geom(name="target", type=box, size=marker,
                            pos=[*scene.target_pos[:2], 0.0005], quat=yaw_quat(scene.target_yaw),
                            contype=0, conaffinity=0, rgba=[0.15, 0.55, 0.30, 1])
    return spec.compile()
