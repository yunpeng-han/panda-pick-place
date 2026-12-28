"""Inverse kinematics: damped least squares (Levenberg-Marquardt) with several seeds.

Each iteration linearises the pose error e = [p_des - p, rotvec(R_des R^T)] and solves

    dq = J^T (J J^T + lambda^2 I)^-1 e

The plain pseudo-inverse (lambda = 0) produces huge steps near singularities, where J J^T
is almost rank deficient; the damping bounds them. The damping follows the error,

    lambda^2 = 1/2 |e|^2 + damping_min          (after Sugihara, 2011)

so the solver is cautious far from the goal and converges almost like Newton close to it.

A 7-DOF arm reaches the same pose with a whole family of configurations. solve_multi()
starts from several seeds and returns the distinct solutions, sorted by distance to q_ref.
"""

from dataclasses import dataclass

import numpy as np

from .robot import RobotModel, rotation_error


@dataclass
class IKResult:
    success: bool
    q: np.ndarray
    pos_err: float
    rot_err: float
    iters: int


def solve(robot: RobotModel, p_des, R_des, q0, cfg: dict) -> IKResult:
    c = cfg["ik"]
    q = np.clip(q0, robot.q_min, robot.q_max)
    for it in range(c["max_iters"] + 1):
        p, R = robot.fk(q)
        e = np.concatenate([p_des - p, rotation_error(R_des, R)])
        pos_err, rot_err = np.linalg.norm(e[:3]), np.linalg.norm(e[3:])
        if pos_err < c["pos_tol"] and rot_err < c["rot_tol"]:
            return IKResult(True, q, pos_err, rot_err, it)
        J = robot.jacobian(q)
        lam2 = 0.5 * e @ e + c["damping_min"]
        dq = J.T @ np.linalg.solve(J @ J.T + lam2 * np.eye(6), e)
        dq *= min(1.0, c["max_step"] / (np.abs(dq).max() + 1e-12))
        q = np.clip(q + dq, robot.q_min, robot.q_max)
    return IKResult(False, q, pos_err, rot_err, it)


def solve_multi(robot: RobotModel, p_des, R_des, q_ref, cfg: dict, rng, is_valid=None):
    """All distinct solutions found from q_ref and random seeds, closest to q_ref first.

    is_valid(q) can reject solutions, for example those in collision.
    """
    c = cfg["ik"]
    seeds = [q_ref] + list(rng.uniform(robot.q_min, robot.q_max, (c["num_seeds"] - 1, 7)))
    solutions = []
    for seed in seeds:
        res = solve(robot, p_des, R_des, seed, cfg)
        if not res.success or not robot.within_limits(res.q, c["limit_margin"]):
            continue
        if any(np.abs(res.q - s).max() < 0.05 for s in solutions):
            continue
        if is_valid is None or is_valid(res.q):
            solutions.append(res.q)
    return sorted(solutions, key=lambda q: np.linalg.norm(q - q_ref))
