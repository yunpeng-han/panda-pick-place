"""Large motions between two configurations at rest, with three methods.

All of them start from the same geometric path (RRT-Connect, shortcutting, rounded corners).

  A   conventional timing: trapezoidal speed profile, one speed limit for the whole path
  A+  the same path with the fastest possible timing (TOPP-RA)
  B   trajectory optimisation that starts from A+ and may change path and timing together.
      Falls back to A+ if it does not converge or its result fails a check.

A against A+ shows the effect of the timing alone, A+ against B that of changing the path.
Every trajectory has to pass the same checks: distance to the real meshes, joint limits,
torque limits.
"""

import time

import numpy as np

from . import PlanResult, Trajectory
from .rrt_connect import rrt_connect
from .shortcut import path_length, shortcut
from .topp import build_pieces, concatenate, constant_limits, round_corners, time_optimal

METHODS = ("A", "A+", "B")


def motion_metrics(traj: Trajectory):
    """Joint-space length [rad], duration [s] and smoothness of a trajectory.

    Smoothness is the sum of |delta qdd| over uniform 1 ms samples, with zero acceleration
    before and after the motion: the total variation of the acceleration [rad/s^2]. Unlike
    the integral of the jerk it stays finite when the acceleration jumps."""
    qdd = np.vstack([np.zeros(7), traj.qdd, np.zeros(7)])
    return {"length": path_length(traj.q), "duration": traj.duration,
            "smoothness": float(np.linalg.norm(np.diff(qdd, axis=0), axis=1).sum())}


def check(traj, checker, robot, payload, v_max, a_max):
    """Reason why a finished trajectory may not be executed, or an empty string."""
    if not robot.within_limits(traj.q):
        return "joint position limit"
    if (np.abs(traj.qd) > v_max * 1.001).any() or (np.abs(traj.qdd) > a_max * 1.001).any():
        return "velocity or acceleration limit"
    hit = checker.trajectory_collisions(traj, "verify")
    if hit:
        return f"too close ({', '.join(sorted(hit))})"
    mass, position = payload
    for i in range(0, len(traj.t), 5):
        tau = robot.inverse_dynamics(traj.q[i], traj.qd[i], traj.qdd[i], mass, position)
        if (np.abs(tau) > robot.tau_max).any():
            return "torque limit"
    return ""


def plan_free_motion(checker, robot, q_start, q_goal, v_max, a_max, dt, rng, cfg,
                     method="A+", optimizer=None, boxes=None, payload=(0.0, np.zeros(3))):
    """The planning time covers everything up to the checked trajectory, for B including the
    initial trajectory A+ and unsuccessful optimisations."""
    start_time = time.perf_counter()
    c = cfg["rrt"]
    margin = cfg["ik"]["limit_margin"] / 2
    path, info = rrt_connect(q_start, q_goal, checker.is_free, checker.edge_free,
                             robot.q_min + margin, robot.q_max - margin, rng, cfg)
    info["method"] = method

    def result(trajectory=None, reason=""):
        if trajectory is not None:
            info.update(motion_metrics(trajectory))
        return PlanResult(trajectory is not None, trajectory,
                          time.perf_counter() - start_time, reason, info)

    if path is None:
        return result(reason=f"RRT-Connect: {info['reason']}")
    info["rrt_length"] = path_length(path)
    path = shortcut(path, checker.edge_free, rng, c["shortcut_iters"])
    s = cfg["smoothing"]
    radii = round_corners(path, checker.is_free, s["max_radius"], s["halvings"], checker.step)
    info["corners"], info["stops"] = len(radii), int(np.sum(radii == 0))
    sections = build_pieces(path, radii)

    timing = constant_limits if method == "A" else time_optimal
    trajectory = concatenate([timing(pieces, v_max, a_max, dt) for pieces in sections])
    if method == "B":
        solution = optimizer.solve(trajectory, checker, boxes, robot, v_max, a_max, dt)
        failure = solution.reason or check(solution.trajectory, checker, robot, payload, v_max, a_max)
        info["trajopt"] = {**solution.info, "failure": failure}
        if not failure:
            return result(solution.trajectory)
    failure = check(trajectory, checker, robot, payload, v_max, a_max)
    return result(reason=f"final check: {failure}") if failure else result(trajectory)
