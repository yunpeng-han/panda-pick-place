import numpy as np
import pytest

from panda_pp.planning.free_motion import plan_free_motion
from panda_pp.planning.rrt_connect import rrt_connect
from panda_pp.planning.shortcut import path_length, shortcut
from panda_pp.planning.topp import build_pieces, concatenate, round_corners, time_optimal

DT = 0.001


@pytest.fixture
def query(robot, cluttered_checker, rng):
    """Two free configurations with the direct way between them blocked."""
    def sample():
        while True:
            q = robot.home_q + rng.uniform(-1.2, 1.2, 7)
            p, _ = robot.fk(q)
            if (robot.within_limits(q, 0.05) and p[2] < 0.35 and np.hypot(*p[:2]) > 0.35
                    and cluttered_checker.is_free(q)):
                return q
    while True:
        a, b = sample(), sample()
        if not cluttered_checker.edge_free(a, b):
            return a, b


def search(query, checker, robot, cfg, seed=0):
    return rrt_connect(*query, checker.is_free, checker.edge_free, robot.q_min, robot.q_max,
                       np.random.default_rng(seed), cfg)


def assert_clear(checker, path, step=0.002):
    """Five times finer than the planner's own check."""
    for a, b in zip(path[:-1], path[1:]):
        for u in np.linspace(0, 1, int(np.ceil(np.abs(b - a).max() / step)) + 1):
            assert checker.is_free(a + u * (b - a), "verify")


def test_rrt_path_connects_and_is_collision_free(query, cluttered_checker, robot, cfg):
    path, info = search(query, cluttered_checker, robot, cfg)
    assert path is not None and len(path) > 2 and not info["direct"]
    np.testing.assert_array_equal(path[0], query[0])
    np.testing.assert_array_equal(path[-1], query[1])
    assert robot.within_limits(path)
    assert_clear(cluttered_checker, path)


def test_rrt_is_reproducible(query, cluttered_checker, robot, cfg):
    a, b = (search(query, cluttered_checker, robot, cfg, seed=3)[0] for _ in range(2))
    np.testing.assert_array_equal(a, b)


def test_rrt_reports_why_it_failed(query, cluttered_checker, robot, cfg):
    in_table = robot.home_q + [0, 1.3, 0, 0, 0, 0, 0]
    path, info = search((query[0], in_table), cluttered_checker, robot, cfg)
    assert path is None and "goal" in info["reason"]
    few = {**cfg, "rrt": {**cfg["rrt"], "max_iters": 0}}
    path, info = search(query, cluttered_checker, robot, few)
    assert path is None and "iteration limit" in info["reason"]


def test_shortcut_shortens_and_stays_free(query, cluttered_checker, robot, cfg, rng):
    path, _ = search(query, cluttered_checker, robot, cfg)
    short = shortcut(path, cluttered_checker.edge_free, rng, 100)
    np.testing.assert_allclose(short[[0, -1]], path[[0, -1]])
    assert path_length(short) <= path_length(path) + 1e-9
    assert_clear(cluttered_checker, short)


def check_trajectory(traj, v, a):
    assert np.all(np.abs(traj.qd) <= v * (1 + 1e-6)) and np.all(np.abs(traj.qdd) <= a * (1 + 1e-6))
    np.testing.assert_allclose(traj.qd[[0, -1]], 0, atol=1e-9)
    # q, qd, qdd belong together: integrating one gives the other.
    mid = (traj.qd[1:] + traj.qd[:-1]) / 2 * DT
    np.testing.assert_allclose(traj.q[0] + np.cumsum(mid, axis=0), traj.q[1:], atol=2e-4)
    np.testing.assert_allclose(np.diff(traj.qd, axis=0) / DT, traj.qdd[:-1], atol=2.5 * a.max() * 0.5)
    assert np.abs(np.diff(traj.qd, axis=0)).max() <= a.max() * DT * 1.01


def test_timing_of_a_straight_line_is_optimal(robot):
    """The fastest rest-to-rest motion on a line is a trapezoid: T = L/v + v/a."""
    v, a = 0.5 * robot.v_max, 0.5 * robot.a_max
    q1 = robot.home_q + [0.9, 0.3, 0.2, 0.1, 0, 0, 0]
    traj = time_optimal(build_pieces(np.array([robot.home_q, q1]), [])[0], v, a, DT)
    check_trajectory(traj, v, a)
    np.testing.assert_allclose(traj.q[-1], q1)
    optimal = 0.9 / v[0] + v[0] / a[0]
    assert optimal <= traj.duration < optimal * 1.02


def test_rounded_corners_respect_limits_without_stopping(robot, rng):
    v, a = 0.5 * robot.v_max, 0.5 * robot.a_max
    for _ in range(10):
        path = robot.home_q + np.vstack([np.zeros(7), np.cumsum(rng.uniform(-0.5, 0.5, (4, 7)), 0)])
        radii = round_corners(path, lambda q: True, 0.4, 5, 0.01)
        assert np.all(radii > 0)
        traj = concatenate([time_optimal(p, v, a, DT) for p in build_pieces(path, radii)])
        check_trajectory(traj, v, a)
        np.testing.assert_allclose(traj.q[[0, -1]], path[[0, -1]])
        assert np.linalg.norm(traj.qd[10:-10], axis=1).min() > 0.01  # keeps moving


def test_colliding_corner_gets_smaller_radius_then_a_stop(robot):
    corner = robot.home_q + [0.5, 0, 0, 0, 0, 0, 0]
    path = np.array([robot.home_q, corner, corner + [0, 0.5, 0, 0, 0, 0, 0]])
    full = round_corners(path, lambda q: True, 0.4, 5, 0.01)[0]
    # Only configurations close to the corner path are free.
    tight = round_corners(path, lambda q: min(corner[0] - q[0], q[1] - corner[1]) < 0.02,
                          0.4, 5, 0.01)[0]
    assert 0 < tight < full
    radii = round_corners(path, lambda q: False, 0.4, 5, 0.01)
    assert radii[0] == 0
    v, a = 0.5 * robot.v_max, 0.5 * robot.a_max
    parts = [time_optimal(p, v, a, DT) for p in build_pieces(path, radii)]
    assert len(parts) == 2
    traj = concatenate(parts)
    check_trajectory(traj, v, a)
    at_corner = np.linalg.norm(traj.q - corner, axis=1).argmin()
    np.testing.assert_allclose(traj.q[at_corner], corner, atol=1e-9)
    np.testing.assert_allclose(traj.qd[at_corner], 0, atol=1e-9)


def test_complete_motion_planner(query, cluttered_checker, robot, cfg, rng):
    v, a = 0.5 * robot.v_max, 0.5 * robot.a_max
    res = plan_free_motion(cluttered_checker, robot, *query, v, a, DT, rng, cfg)
    assert res.success and res.planning_time > 0
    np.testing.assert_allclose(res.trajectory.q[[0, -1]], query)
    check_trajectory(res.trajectory, v, a)
    assert robot.within_limits(res.trajectory.q)
    for q in res.trajectory.q[::2]:
        assert cluttered_checker.is_free(q, "verify")
