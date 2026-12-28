import numpy as np
import pytest

from panda_pp.planning.cartesian import plan_line
from panda_pp.planning.time_param import LinePath, SplinePath, parametrize
from panda_pp.robot import rotation_error

DT = 0.001


def check_limits(robot, traj, v_max, a_max):
    assert robot.within_limits(traj.q)
    assert np.all(np.abs(traj.qd) <= v_max + 1e-9)
    assert np.all(np.abs(traj.qdd) <= a_max + 1e-9)
    # Starts and ends at rest.
    assert np.allclose(traj.qd[[0, -1]], 0) and np.allclose(traj.qdd[[0, -1]], 0, atol=1e-6)
    # qd and qdd really are the derivatives of q.
    np.testing.assert_allclose(np.gradient(traj.q, DT, axis=0)[1:-1], traj.qd[1:-1], atol=1e-3)
    np.testing.assert_allclose(np.gradient(traj.qd, DT, axis=0)[1:-1], traj.qdd[1:-1], atol=0.05)


@pytest.mark.parametrize("scale", [0.5, 0.3])
def test_joint_motion_respects_limits(robot, rng, scale):
    v, a = scale * robot.v_max, scale * robot.a_max
    for q0, q1 in rng.uniform(robot.q_min, robot.q_max, (20, 2, 7)):
        traj = parametrize(LinePath(q0, q1), v, a, DT)
        np.testing.assert_allclose(traj.q[[0, -1]], [q0, q1], atol=1e-9)
        check_limits(robot, traj, v, a)
        # Not needlessly slow: some joint comes close to one of its limits.
        use = max(np.max(np.abs(traj.qd) / v), np.max(np.abs(traj.qdd) / a) ** 0.5)
        assert use > 0.98


def test_spline_passes_through_waypoints(rng):
    y = rng.normal(size=(9, 7))
    q, _, _ = SplinePath(y)(np.linspace(0, 1, 9))
    np.testing.assert_allclose(q, y, atol=1e-9)


def test_line_is_straight_and_respects_limits(robot, cfg):
    v, a = 0.5 * robot.v_max, 0.5 * robot.a_max
    down = np.array([0, 0, -0.12])
    res = plan_line(robot, robot.home_q, down, v, a, DT, cfg)
    assert res.success and res.planning_time > 0
    traj = res.trajectory
    check_limits(robot, traj, v, a)
    p0, R0 = robot.fk(robot.home_q)
    for q in traj.q[::20]:
        p, R = robot.fk(q)
        assert np.linalg.norm((p - p0)[:2]) < 1e-4
        assert np.linalg.norm(rotation_error(R0, R)) < 1e-3
    np.testing.assert_allclose(robot.fk(traj.q[-1])[0], p0 + down, atol=1e-4)
    speed = np.linalg.norm([robot.jacobian(q)[:3] @ qd for q, qd in
                            zip(traj.q[::20], traj.qd[::20])], axis=1)
    assert speed.max() <= cfg["motion"]["line_speed"] * 1.01


def test_line_out_of_reach_reports_a_reason(robot, cfg):
    res = plan_line(robot, robot.home_q, np.array([0.8, 0, 0]), robot.v_max, robot.a_max, DT, cfg)
    assert not res.success and res.trajectory is None and res.reason
