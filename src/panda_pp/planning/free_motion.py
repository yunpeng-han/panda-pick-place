"""Method A for large motions: RRT-Connect, shortcutting, rounded corners, fastest timing."""

import time

import numpy as np

from . import PlanResult
from .rrt_connect import rrt_connect
from .shortcut import path_length, shortcut
from .topp import build_pieces, concatenate, round_corners, time_optimal


def plan_free_motion(checker, robot, q_start, q_goal, v_max, a_max, dt, rng, cfg) -> PlanResult:
    """Collision-free motion between two configurations at rest.

    The search keeps d_safe + plan_buffer; the finished trajectory is checked again at its
    own time samples against d_safe."""
    start_time = time.perf_counter()
    c = cfg["rrt"]
    margin = cfg["ik"]["limit_margin"] / 2
    path, info = rrt_connect(q_start, q_goal, checker.is_free, checker.edge_free,
                             robot.q_min + margin, robot.q_max - margin, rng, cfg)

    def result(trajectory=None, reason=""):
        return PlanResult(trajectory is not None, trajectory,
                          time.perf_counter() - start_time, reason, info)

    if path is None:
        return result(reason=f"RRT-Connect: {info['reason']}")
    info["rrt_length"] = path_length(path)
    path = shortcut(path, checker.edge_free, rng, c["shortcut_iters"])
    info["path"], info["length"] = path, path_length(path)

    s = cfg["smoothing"]
    radii = round_corners(path, checker.is_free, s["max_radius"], s["halvings"], checker.step)
    info["corners"], info["stops"] = len(radii), int(np.sum(radii == 0))
    trajectory = concatenate([time_optimal(pieces, v_max, a_max, dt)
                              for pieces in build_pieces(path, radii)])
    hit = checker.trajectory_collisions(trajectory, "verify")
    if hit:
        return result(reason=f"final check: too close ({', '.join(sorted(hit))})")
    return result(trajectory)
