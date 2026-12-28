"""Collision checks with MuJoCo's own collision detection.

The planner's checker and the monitor of the running simulation use the same contact
categories, so "collision" means the same thing in both. MuJoCo collides meshes as convex
hulls, which slightly over-estimates the links.
"""

import mujoco
import numpy as np

# Contact categories
ROBOT, FINGER, OBJECT, TABLE, OBSTACLE, OTHER = range(6)

FINGER_FINGER = (FINGER, FINGER)
FINGER_OBJECT = (FINGER, OBJECT)
OBJECT_TABLE = (OBJECT, TABLE)


class ContactClassifier:
    """Maps contacts to category pairs and finds those that are not explicitly allowed."""

    def __init__(self, model: mujoco.MjModel):
        self.model = model
        self.category = np.array([self._categorise(model, g) for g in range(model.ngeom)])

    @staticmethod
    def _categorise(model, geom):
        body = model.body(model.geom_bodyid[geom]).name
        if body in ("left_finger", "right_finger"):
            return FINGER
        if body == "hand" or body.startswith("link"):
            return ROBOT
        if body.startswith("obstacle"):
            return OBSTACLE
        return {"object": OBJECT, "table": TABLE}.get(body, OTHER)

    def pair_name(self, g1, g2):
        names = (self.model.body(self.model.geom_bodyid[g]).name or "world" for g in (g1, g2))
        return "-".join(sorted(names))

    def violations(self, data: mujoco.MjData, allowed=()):
        """Names of the body pairs in contact whose category pair is not in `allowed`."""
        if data.ncon == 0:
            return set()
        bad = set()
        for g1, g2 in data.contact.geom:
            pair = tuple(sorted((int(self.category[g1]), int(self.category[g2]))))
            if pair not in allowed:
                bad.add(self.pair_name(g1, g2))
        return bad


class CollisionChecker:
    """Checks arm configurations against the arm itself, the table, obstacles and the object.

    The object is either standing somewhere (set_object_pose) or attached to the TCP
    (attach_object), in which case it moves with the arm and is checked as part of it.

    Every check has a mode, which sets the distance that each pair of categories must keep:

      "plan"    large motions while searching: d_safe + plan_buffer to everything around the
                arm. The buffer covers what lies between the discrete samples of an edge.
      "verify"  the finished trajectory of a large motion: d_safe.
      "line"    approach, lift, lower, retreat: only line_clearance, and the contacts that
                grasping needs (fingers-object, object-table) are allowed.

    The arm may come close to itself: self-collision always means actual contact.
    `model` must be compiled with a contact margin (scene.build_model(..., margin)) of at
    least d_safe + plan_buffer, so that MuJoCo reports pairs before they touch.
    """

    def __init__(self, model, robot, cfg, object_size=None):
        c = cfg["collision"]
        self.robot, self.model, self.object_size = robot, model, object_size
        self.data = mujoco.MjData(model)
        self.classifier = ContactClassifier(model)
        self.object_qadr = model.joint("object_free").qposadr[0]
        category, solid = self.classifier.category, model.geom_contype > 0
        self.obstacle_geoms = np.flatnonzero(solid & (category == OBSTACLE))
        self.moving_geoms = np.flatnonzero(solid & np.isin(category, (ROBOT, FINGER, OBJECT)))
        self.step = c["check_step"]
        self.open_finger_q = cfg["gripper"]["max_width"] / 2
        self.distances = {"plan": c["d_safe"] + c["plan_buffer"], "verify": c["d_safe"],
                          "line": c["line_clearance"]}
        self.num_checks = 0
        self.set_object_pose([0, 0, -10], np.eye(3))

    # --- object state ---

    def set_object_pose(self, pos, R):
        """The object stands at a fixed pose and the gripper is open."""
        self.attached, self.finger_q = None, self.open_finger_q
        self._write_object(pos, R)
        self.required = {m: self._required_distance(m) for m in self.distances}

    def attach_object(self, pos_in_tcp, R_in_tcp, width):
        """The object is fixed to the TCP and the fingers are closed to its width."""
        self.attached, self.finger_q = (np.array(pos_in_tcp), np.array(R_in_tcp)), width / 2
        self.required = {m: self._required_distance(m) for m in self.distances}

    def _required_distance(self, mode):
        """Matrix of the distance every category pair must keep; -inf: contact is allowed."""
        far, held, line = self.distances[mode], self.attached is not None, mode == "line"
        D = np.zeros((6, 6))

        def put(a, b, value):
            D[a, b] = D[b, a] = value

        for part in (ROBOT, FINGER, OBJECT):
            for env in (TABLE, OBSTACLE, OTHER):
                put(part, env, far)
        put(ROBOT, OBJECT, 0.0 if held or line else far)
        put(FINGER, OBJECT, -np.inf if held or line else far)
        if not held:
            for env in (TABLE, OBSTACLE, OTHER):
                put(OBJECT, env, -np.inf)  # a standing object is not ours to move
        elif line:
            put(OBJECT, TABLE, -np.inf)
        return D

    def _write_object(self, pos, R):
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, np.asarray(R, float).ravel())
        self.data.qpos[self.object_qadr:self.object_qadr + 3] = pos
        self.data.qpos[self.object_qadr + 3:self.object_qadr + 7] = quat

    # --- queries ---

    def _too_close(self, q, mode):
        """Geom pairs that violate their required distance at configuration q."""
        self.num_checks += 1
        if self.attached is not None:
            p, R = self.robot.fk(q)
            p_rel, R_rel = self.attached
            self._write_object(p + R @ p_rel, R @ R_rel)
        self.data.qpos[self.robot.qadr] = q
        self.data.qpos[self.robot.finger_qadr] = self.finger_q
        mujoco.mj_kinematics(self.model, self.data)
        mujoco.mj_collision(self.model, self.data)
        if self.data.ncon == 0:
            return self.data.contact.geom
        contact = self.data.contact
        a, b = self.classifier.category[contact.geom].T
        return contact.geom[contact.dist < self.required[mode][a, b]]

    def is_free(self, q, mode="plan"):
        return len(self._too_close(q, mode)) == 0

    def collisions(self, q, mode="plan"):
        """Names of the body pairs that are too close; empty means q is fine."""
        return {self.classifier.pair_name(*pair) for pair in self._too_close(q, mode)}

    def edge_free(self, a, b, mode="plan"):
        """Straight joint-space edge, sampled with a fixed joint step.

        The samples are visited coarse to fine (middle first): a blocked edge is usually
        rejected after a few checks."""
        n = max(1, int(np.ceil(np.abs(b - a).max() / self.step)))
        return all(self.is_free(a + i / n * (b - a), mode) for i in _coarse_to_fine(n))

    def path_collisions(self, path, mode="plan"):
        """First violation along densely sampled configurations, as body pair names."""
        path = np.atleast_2d(path)
        for a, b in zip(path[:-1], path[1:]):
            n = max(1, int(np.ceil(np.abs(b - a).max() / self.step)))
            for i in range(n + 1):
                hit = self.collisions(a + i / n * (b - a), mode)
                if hit:
                    return hit
        return set()

    def trajectory_collisions(self, traj, mode="verify", stride=5):
        """Check the time samples of a finished trajectory themselves, every 5 ms."""
        for q in np.vstack([traj.q[::stride], traj.q[-1:]]):
            hit = self.collisions(q, mode)
            if hit:
                return hit
        return set()

    def obstacle_clearance(self, q, finger_q, object_qpos, limit=0.2):
        """Distance from the arm and the object to the nearest obstacle in a measured state.

        Computed pair by pair with mj_geomDistance instead of contacts, so that it does not
        share the contact margin or the category rules with the checks above."""
        self.data.qpos[self.robot.qadr] = q
        self.data.qpos[self.robot.finger_qadr] = finger_q
        self.data.qpos[self.object_qadr:self.object_qadr + 7] = object_qpos
        mujoco.mj_kinematics(self.model, self.data)
        best, fromto = limit, np.empty(6)
        for o in self.obstacle_geoms:
            for g in self.moving_geoms:
                # bounding spheres first: skips most pairs
                gap = (np.linalg.norm(self.data.geom_xpos[g] - self.data.geom_xpos[o])
                       - self.model.geom_rbound[g] - self.model.geom_rbound[o])
                if gap < best:
                    best = min(best, mujoco.mj_geomDistance(self.model, self.data, int(g), int(o),
                                                            best, fromto))
        return best


_ORDER_CACHE = {}


def _coarse_to_fine(n):
    """0..n ordered by bisection: ends first, then the middle, then the quarters, ..."""
    if n not in _ORDER_CACHE:
        order, seen, step = [0, n], {0, n}, n
        while len(seen) <= n:
            step /= 2
            for x in np.arange(step, n, step):
                i = int(round(x))
                if i not in seen:
                    seen.add(i)
                    order.append(i)
        _ORDER_CACHE[n] = order
    return _ORDER_CACHE[n]
