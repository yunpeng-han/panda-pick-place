import numpy as np

from panda_pp import ik
from panda_pp.robot import rotation_error


def test_solutions_reach_the_pose(robot, cfg, rng):
    """Poses that are reachable by construction; every success must hold up in FK."""
    solved = 0
    for q_true in rng.uniform(robot.q_min + 0.2, robot.q_max - 0.2, (50, 7)):
        p, R = robot.fk(q_true)
        solutions = ik.solve_multi(robot, p, R, robot.home_q, cfg, rng)
        solved += bool(solutions)
        for q in solutions:
            p2, R2 = robot.fk(q)
            assert np.linalg.norm(p - p2) < cfg["ik"]["pos_tol"]
            assert np.linalg.norm(rotation_error(R, R2)) < cfg["ik"]["rot_tol"]
            assert robot.within_limits(q)
    assert solved >= 48


def test_multiple_seeds_find_distinct_solutions_in_order(robot, cfg, rng):
    p, R = robot.fk(robot.home_q)
    solutions = ik.solve_multi(robot, p + [0.1, 0.1, -0.2], R, robot.home_q, cfg, rng)
    assert len(solutions) >= 2
    dist = [np.linalg.norm(q - robot.home_q) for q in solutions]
    assert dist == sorted(dist)


def test_unreachable_pose_fails(robot, cfg):
    _, R = robot.fk(robot.home_q)
    assert not ik.solve(robot, np.array([1.5, 0, 0.3]), R, robot.home_q, cfg).success
