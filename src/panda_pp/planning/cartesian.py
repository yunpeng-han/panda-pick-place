"""Straight-line TCP motion with constant orientation: approach, lift, lower, retreat."""

import time

import numpy as np

from .. import ik
from . import PlanResult
from .time_param import PEAK_SPEED, SplinePath, parametrize


def plan_line(robot, q_start, displacement, v_max, a_max, dt, cfg) -> PlanResult:
    """Move the TCP by `displacement` (world frame) from q_start.

    IK runs waypoint by waypoint, each one starting from the previous solution, so the arm
    stays on the same branch of solutions. If neighbouring waypoints still differ by more
    than max_joint_jump the arm would swing between them and leave the line: that is a
    failure, not something to interpolate over.
    """
    start_time = time.perf_counter()

    def result(trajectory=None, reason=""):
        elapsed = time.perf_counter() - start_time
        return PlanResult(trajectory is not None, trajectory, elapsed, reason)

    c = cfg["cartesian"]
    p0, R = robot.fk(q_start)
    length = np.linalg.norm(displacement)
    n = max(3, int(np.ceil(length / c["waypoint_spacing"])))
    waypoints = [np.asarray(q_start, float)]
    for u in np.linspace(0, 1, n + 1)[1:]:
        res = ik.solve(robot, p0 + u * np.asarray(displacement), R, waypoints[-1], cfg)
        if not res.success:
            return result(reason=f"line: no IK solution at {u:.0%}")
        if np.abs(res.q - waypoints[-1]).max() > c["max_joint_jump"]:
            return result(reason=f"line: joint jump at {u:.0%}")
        if not robot.within_limits(res.q, cfg["ik"]["limit_margin"]):
            return result(reason=f"line: joint limit at {u:.0%}")
        waypoints.append(res.q)

    min_duration = PEAK_SPEED * length / cfg["motion"]["line_speed"]
    return result(parametrize(SplinePath(waypoints), v_max, a_max, dt, min_duration))
