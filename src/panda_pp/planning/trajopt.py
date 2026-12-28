"""Method B: trajectory optimisation with CasADi and IPOPT.

Variables at N equally spaced knots: q, qd, qdd, and the total time T. With h = T / (N - 1)
and an acceleration that is linear between knots,

    qd[k+1] = qd[k] + h/2 (qdd[k] + qdd[k+1])
    q[k+1]  = q[k] + h qd[k] + h^2/6 (2 qdd[k] + qdd[k+1])

are exact, not an approximation. The cost is

    w_t T + w_a mean |qdd / a_max|^2 + w_j sum |delta qdd / a_max|^2

where the acceleration counts as zero before the start and after the end. Constraints:

    q fixed at both ends, qd = 0 there, joint position limits
    |qdd| <= a_max at the knots; it is linear in between, so this holds everywhere
    |qd| <= v_max at the knots and |qd + h/2 qdd| <= v_max. qd is a parabola between knots
        and these are its Bezier control points, so this also holds everywhere
    distance(sphere, box) >= clearance for the spheres that cover the arm, the hand and the
        held object, against obstacles, table and a standing object

The distance from a point x (in the frame of the box, half size b) to a box is
sqrt(sum max(|x_i| - b_i, 0)^2). It is smooth wherever it is positive, which the constraint
guarantees, so no further approximation is needed.

The problem is not convex. IPOPT finds a local optimum near the initial guess, the trajectory
of method A+. Spheres and knots are both approximations; the result therefore only counts if
the dense trajectory passes the check with the real meshes in MuJoCo.
"""

import time
from dataclasses import dataclass

import casadi as ca
import mujoco
import numpy as np
import yaml

from .. import ROOT
from . import Trajectory
from .spheres import box_spheres
from .symbolic_fk import fixed_in_link7, link_poses

SPHERE_FILE = ROOT / "models" / "panda_spheres.yaml"
LINKS = range(2, 8)  # links 0 and 1 cannot reach anything


@dataclass
class Solution:
    trajectory: Trajectory | None
    reason: str
    info: dict


class TrajectoryOptimizer:
    """Holds what does not depend on the scene: spheres of the arm and symbolic distances."""

    def __init__(self, model, cfg):
        ca.has_nlpsol("ipopt")  # loads IPOPT here, so that the first solve is not timed with it
        self.model, self.cfg = model, cfg["trajopt"]
        with open(SPHERE_FILE) as f:
            data = yaml.safe_load(f)["spheres"]
        self.arm = {b: np.array(rows) for b, rows in data.items()}  # rows: x y z radius
        q, c, box = ca.SX.sym("q", 7), ca.SX.sym("c", 3), ca.SX.sym("box", 8)
        poses = link_poses(model, q)
        self.centre, self.distance = {}, {}
        for i in LINKS:
            p, R = poses[i - 1]
            x = p + R @ c
            d = x - box[:3]
            cs, sn, half = box[3], box[4], box[5:8]
            local = ca.vertcat(cs * d[0] + sn * d[1], -sn * d[0] + cs * d[1], d[2])
            outside = ca.fmax(ca.fabs(local) - half, 0)
            self.centre[i] = ca.Function(f"centre{i}", [q, c], [x])
            self.distance[i] = ca.Function(f"distance{i}", [q, c, box],
                                           [ca.sqrt(ca.sumsqr(outside) + 1e-10)])

    # --- geometry ---

    def spheres(self, checker):
        """All spheres that move with the arm: (link index, centre in the link, radius)."""
        link, centre, radius = [], [], []

        def add(i, points, r):
            link.extend([i] * len(r))
            centre.append(points)
            radius.append(r)

        for i in LINKS:
            s = self.arm[f"link{i}"]
            add(i, s[:, :3], s[:, 3])
        s = self.arm["hand"]
        add(7, fixed_in_link7(self.model, "hand", s[:, :3]), s[:, 3])
        for side in ("left_finger", "right_finger"):
            s = self.arm["left_finger"]  # both fingers have the same shape
            add(7, fixed_in_link7(self.model, side, s[:, :3], checker.finger_q), s[:, 3])
        if checker.attached is not None:
            p, R = checker.attached
            c, r = box_spheres(checker.object_size, self.cfg["object_bulge"], self.cfg["object_gap"])
            add(7, fixed_in_link7(self.model, "tcp", p + c @ R.T), r)
        return np.array(link), np.vstack(centre), np.concatenate(radius)

    def distances(self, Q, spheres, boxes):
        """Distances (knots, spheres, boxes) for given joint angles; numeric."""
        link, centre, radius = spheres
        out = np.empty((len(Q), len(link), len(boxes)))
        d = self.data = getattr(self, "data", None) or mujoco.MjData(self.model)
        qadr = [self.model.joint(f"joint{i}").qposadr[0] for i in range(1, 8)]
        for k, q in enumerate(Q):
            d.qpos[qadr] = q
            mujoco.mj_kinematics(self.model, d)
            x = np.empty((len(link), 3))
            for i in LINKS:
                body = self.model.body(f"link{i}").id
                mask = link == i
                x[mask] = d.xpos[body] + centre[mask] @ d.xmat[body].reshape(3, 3).T
            for j, b in enumerate(boxes):
                r = x - b[:3]
                local = np.stack([b[3] * r[:, 0] + b[4] * r[:, 1],
                                  -b[4] * r[:, 0] + b[3] * r[:, 1], r[:, 2]], 1)
                out[k, :, j] = np.linalg.norm(np.maximum(np.abs(local) - b[5:8], 0), axis=1) - radius
        return out

    # --- optimisation ---

    def solve(self, guess: Trajectory, checker, boxes, robot, v_max, a_max, dt) -> Solution:
        """Optimise from an initial trajectory. boxes: rows x y z cos sin hx hy hz."""
        c, start_time = self.cfg, time.perf_counter()
        N = c["knots"]
        grid = np.linspace(0, guess.duration, N)
        Q0 = np.stack([np.interp(grid, guess.t, guess.q[:, j]) for j in range(7)], 1)
        Qd0 = np.stack([np.interp(grid, guess.t, guess.qd[:, j]) for j in range(7)], 1)
        Qdd0 = np.clip(np.gradient(Qd0, grid, axis=0), -a_max, a_max)
        spheres = self.spheres(checker)

        # Close to the fixed end points the arm may be nearer than the sphere model likes:
        # the real shapes were checked there. A pair is never asked for more than it has at
        # that end point. The final check with the meshes decides.
        required = np.full((N, len(spheres[0]), len(boxes)), c["clearance"])
        reference = self.distances(Q0, spheres, boxes)
        near = max(1, int(round(c["end_fraction"] * N)))
        required[:near] = np.minimum(required[:near], reference[0] - 1e-4)
        required[-near:] = np.minimum(required[-near:], reference[-1] - 1e-4)

        active = self._nearest(reference - required, c["activation"], c["nearest"])
        info = {"rounds": 0, "iterations": 0, "status": "", "constraints": 0}
        z = (Q0, Qd0 / v_max, Qdd0 / a_max, guess.duration)
        for _ in range(c["max_rounds"]):
            info["rounds"] += 1
            z, stats = self._solve_nlp(z, active, required, spheres, boxes, robot, v_max, a_max)
            info["status"] = stats["return_status"]
            info["iterations"] += stats["iter_count"]
            info["constraints"] = int(active.sum())
            if not stats["success"]:
                info["solve_time"] = time.perf_counter() - start_time
                return Solution(None, f"solver: {info['status']}", info)
            # Pairs that were left out because they were far from the initial guess
            margin = self.distances(z[0], spheres, boxes) - required
            missing = (margin < -c["tolerance"]) & ~active
            if not missing.any():
                break
            active |= missing | self._nearest(margin, c["activation"], c["nearest"])
        info["solve_time"] = time.perf_counter() - start_time
        info["cost_time"] = float(z[3])
        return Solution(self._sample(z, v_max, a_max, dt), "", info)

    @staticmethod
    def _nearest(margin, activation, count):
        """For each knot and box the `count` most critical spheres closer than `activation`."""
        order = np.argsort(margin, axis=1)
        rank = np.empty_like(order)
        np.put_along_axis(rank, order, np.arange(margin.shape[1])[None, :, None], axis=1)
        return (rank < count) & (margin < activation)

    def _solve_nlp(self, z0, active, required, spheres, boxes, robot, v_max, a_max):
        c, N = self.cfg, len(z0[0])
        link, centre, radius = spheres
        Q, V, A, T = ca.MX.sym("Q", 7, N), ca.MX.sym("V", 7, N), ca.MX.sym("A", 7, N), ca.MX.sym("T")
        h = T / (N - 1)
        v, a = ca.DM(v_max), ca.DM(a_max)  # V = qd / v_max, A = qdd / a_max
        vr, ar = ca.repmat(v, 1, N - 1), ca.repmat(a, 1, N - 1)
        Qk, Vk, Ak, An = Q[:, :-1], V[:, :-1], A[:, :-1], A[:, 1:]
        g, lower, upper = [], [], []

        def constrain(expr, lo, hi):
            g.append(ca.vec(expr))
            lower.append(np.broadcast_to(lo, expr.numel()))
            upper.append(np.broadcast_to(hi, expr.numel()))

        constrain(Q[:, 1:] - Qk - h * vr * Vk - h**2 / 6 * ar * (2 * Ak + An), 0, 0)
        constrain(V[:, 1:] - Vk - h / 2 * ar / vr * (Ak + An), 0, 0)
        constrain(Vk + h / 2 * ar / vr * Ak, -1, 1)
        for i in LINKS:
            k, s, b = np.nonzero(active & (link == i)[None, :, None])
            if len(k):
                d = self.distance[i].map(len(k))(Q[:, k.tolist()], centre[s].T, boxes[b].T)
                constrain(d.T, required[k, s, b] + radius[s], np.inf)

        jumps = ca.horzcat(A[:, 0], An - Ak, A[:, -1])
        cost = (c["w_time"] * T + c["w_accel"] / N * ca.sumsqr(A) + c["w_jerk"] * ca.sumsqr(jumps))
        margin = 0.02
        q_lo, q_hi = np.tile(robot.q_min + margin, (N, 1)), np.tile(robot.q_max - margin, (N, 1))
        v_lo, v_hi = -np.ones((N, 7)), np.ones((N, 7))
        q_lo[[0, -1]] = q_hi[[0, -1]] = z0[0][[0, -1]]
        v_lo[[0, -1]] = v_hi[[0, -1]] = 0.0
        lbx = np.concatenate([q_lo.ravel(), v_lo.ravel(), -np.ones(7 * N), [0.05]])
        ubx = np.concatenate([q_hi.ravel(), v_hi.ravel(), np.ones(7 * N), [20.0]])
        x = ca.vertcat(ca.vec(Q), ca.vec(V), ca.vec(A), T)
        x0 = np.concatenate([z0[0].ravel(), z0[1].ravel(), z0[2].ravel(), [z0[3]]])
        options = {"print_time": False, "ipopt": {"print_level": 0, "sb": "yes", **c["ipopt"]}}
        solver = ca.nlpsol("trajopt", "ipopt", {"x": x, "f": cost, "g": ca.vertcat(*g)}, options)
        res = solver(x0=x0, lbx=lbx, ubx=ubx, lbg=np.concatenate(lower), ubg=np.concatenate(upper))
        xs = np.array(res["x"]).ravel()
        n = 7 * N
        parts = [xs[i * n:(i + 1) * n].reshape(N, 7) for i in range(3)]
        return (*parts, xs[-1]), solver.stats()

    @staticmethod
    def _sample(z, v_max, a_max, dt) -> Trajectory:
        """The piecewise cubic trajectory itself, evaluated every dt."""
        Q, V, A, T = z
        Qd, Qdd, N = V * v_max, A * a_max, len(Q)
        n = int(np.ceil(T / dt - 1e-9))
        stretch, h = n * dt / T, T / (N - 1)
        t = np.arange(n + 1) * dt / stretch
        k = np.clip((t / h).astype(int), 0, N - 2)
        s = (t - k * h)[:, None]
        jerk = (Qdd[k + 1] - Qdd[k]) / h
        q = Q[k] + s * Qd[k] + s**2 / 2 * Qdd[k] + s**3 / 6 * jerk
        qd = Qd[k] + s * Qdd[k] + s**2 / 2 * jerk
        qdd = Qdd[k] + s * jerk
        q[-1], qd[-1] = Q[-1], 0.0
        return Trajectory(np.arange(n + 1) * dt, q, qd / stretch, qdd / stretch**2)
