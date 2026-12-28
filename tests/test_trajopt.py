import copy

import casadi as ca
import mujoco
import numpy as np
import pytest

from panda_pp.planning.free_motion import check, motion_metrics
from panda_pp.planning.spheres import box_spheres
from panda_pp.planning.symbolic_fk import fixed_in_link7, link_poses
from panda_pp.planning.topp import build_pieces, constant_limits, round_corners, time_optimal
from panda_pp.planning.trajopt import TrajectoryOptimizer
from panda_pp.robot import RobotModel
from panda_pp.scene import build_model, sample_scene
from panda_pp.sim import Simulation
from panda_pp.task import PickPlaceTask

DT = 0.001


def test_symbolic_fk_matches_mujoco(robot, rng):
    m, d = robot.model, mujoco.MjData(robot.model)
    q = ca.SX.sym("q", 7)
    poses = link_poses(m, q)
    tcp = fixed_in_link7(m, "tcp", np.zeros((1, 3)))[0]
    p7, R7 = poses[6]
    f = ca.Function("fk", [q], [*(x for pose in poses for x in pose), p7 + R7 @ tcp])
    finger = fixed_in_link7(m, "right_finger", [[0.01, 0.02, 0.03]], finger_q=0.025)[0]
    for angles in rng.uniform(robot.q_min, robot.q_max, (100, 7)):
        out = [np.array(x) for x in f(angles)]
        d.qpos[robot.qadr], d.qpos[robot.finger_qadr] = angles, 0.025
        mujoco.mj_kinematics(m, d)
        for i in range(7):
            body = m.body(f"link{i + 1}").id
            np.testing.assert_allclose(out[2 * i].ravel(), d.xpos[body], atol=1e-6)
            np.testing.assert_allclose(out[2 * i + 1].ravel(), d.xmat[body], atol=1e-6)
        np.testing.assert_allclose(out[-1].ravel(), d.site_xpos[robot.tcp], atol=1e-6)
        b = m.body("right_finger").id
        np.testing.assert_allclose(
            out[12].ravel() + out[13] @ finger,
            d.xpos[b] + d.xmat[b].reshape(3, 3) @ [0.01, 0.02, 0.03], atol=1e-6)


def test_inverse_dynamics_matches_mujoco(cfg, scene, robot, rng):
    """Without payload against mj_inverse; the payload against a model that has the mass
    welded to the hand."""
    payload, offset = 0.27, np.array([0.01, 0.0, 0.03])
    spec = mujoco.MjSpec.from_file(str(__import__("panda_pp").ROOT / "models" / "panda.xml"))
    spec.body("hand").add_body(name="load", pos=np.array([0, 0, 0.1034]) + offset).add_geom(
        type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[1e-3, 0, 0], mass=payload, contype=0, conaffinity=0)
    loaded = spec.compile()
    for model, mass in ((robot.model, 0.0), (loaded, payload)):
        model = copy.copy(model)
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CONTACT)
        model.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_EQUALITY)
        d = mujoco.MjData(model)
        dofs = [model.joint(f"joint{i}").dofadr[0] for i in range(1, 8)]
        adr = [model.joint(f"joint{i}").qposadr[0] for i in range(1, 8)]
        for _ in range(20):
            q = rng.uniform(robot.q_min, robot.q_max)
            qd, qdd = rng.uniform(-1, 1, 7), rng.uniform(-5, 5, 7)
            d.qpos[adr], d.qvel[dofs], d.qacc[:] = q, qd, 0
            d.qacc[dofs] = qdd
            mujoco.mj_inverse(model, d)
            tau = robot.inverse_dynamics(q, qd, qdd, mass, offset)
            np.testing.assert_allclose(tau, d.qfrc_inverse[dofs], atol=2e-3)


def test_box_spheres_cover_the_box():
    size = np.array([0.05, 0.08, 0.09])
    centres, radii = box_spheres(size, bulge=0.006, gap=0.004)
    assert np.all(np.abs(centres) <= size / 2)
    assert np.all(radii <= (size / 2 - np.abs(centres)).min(1) + 0.006 + 1e-6)
    rng = np.random.default_rng(0)
    points = rng.uniform(-size / 2, size / 2, (5000, 3))
    outside = (np.linalg.norm(points[:, None] - centres[None], axis=2) - radii).min(1)
    assert outside.max() < 0.0045


def test_sphere_distances_agree_with_the_meshes(cfg, cluttered, cluttered_checker, rng):
    """Whole arm in a scene: spheres against obstacles, compared with mj_geomDistance."""
    model = build_model(cluttered, cfg)
    robot, opt = RobotModel(model, cfg), TrajectoryOptimizer(model, cfg)
    from panda_pp.task import box_row
    boxes = [box_row(b.size, b.pos, b.yaw) for b in cluttered.obstacles]
    c, errors = cluttered_checker, []
    spheres, far = opt.spheres(c), np.array([0, 0, -10, 1, 0, 0, 0])
    while len(errors) < 60:
        q = robot.home_q + rng.uniform(-1, 1, 7)
        true = c.obstacle_clearance(q, [c.open_finger_q] * 2, far)
        if 0.002 < true < 0.08:
            errors.append(opt.distances([q], spheres, boxes).min() - true)
    assert max(errors) < 0.004 and min(errors) > -0.009


def test_constant_limits_never_faster_than_optimal(robot, rng):
    v, a = 0.5 * robot.v_max, 0.5 * robot.a_max
    for _ in range(10):
        path = robot.home_q + np.vstack([np.zeros(7), np.cumsum(rng.uniform(-0.5, 0.5, (3, 7)), 0)])
        pieces = build_pieces(path, round_corners(path, lambda q: True, 0.4, 5, 0.01))[0]
        slow, fast = constant_limits(pieces, v, a, DT), time_optimal(pieces, v, a, DT)
        assert slow.duration >= fast.duration * 0.999
        for traj in (slow, fast):
            assert np.all(np.abs(traj.qd) <= v * (1 + 1e-6)) and np.all(np.abs(traj.qdd) <= a * (1 + 1e-6))
            np.testing.assert_allclose(traj.q[[0, -1]], path[[0, -1]], atol=1e-9)
        # The same path: every point of one lies on the other.
        gap = np.linalg.norm(slow.q[::50, None] - fast.q[None], axis=2).min(1)
        assert gap.max() < 0.003


@pytest.fixture(scope="module")
def planned(cfg):
    """PREGRASP and TRANSPORT of one scene, planned with every method."""
    scene = sample_scene(cfg, 906, stage=2)
    model = build_model(scene, cfg)
    robot, opt = RobotModel(model, cfg), TrajectoryOptimizer(model, cfg)
    tasks = {}
    for method in ("A", "A+", "B"):
        tasks[method] = PickPlaceTask(Simulation(model, robot, cfg), robot, scene, cfg, 2, method, opt)
        tasks[method]._plan()
    return robot, tasks


def test_methods_share_grasp_and_end_points(planned):
    _, tasks = planned
    assert len({t.grasp.name for t in tasks.values()}) == 1
    for phase in ("PREGRASP", "TRANSPORT"):
        ends = [t.plans[phase].q[[0, -1]] for t in tasks.values()]
        for e in ends[1:]:
            np.testing.assert_allclose(e, ends[0], atol=1e-7)
    a, plus = (tasks[m].motion_info["TRANSPORT"] for m in ("A", "A+"))
    assert a["length"] == pytest.approx(plus["length"], rel=1e-3)


def test_optimised_motion_respects_everything_between_the_knots(planned):
    robot, tasks = planned
    task = tasks["B"]
    for phase, carrying in (("PREGRASP", False), ("TRANSPORT", True)):
        assert task.motion_info[phase]["trajopt"]["failure"] == ""
        traj, (v, a) = task.plans[phase], task._limits(carrying)
        assert np.all(np.abs(traj.qd) <= v * 1.001) and np.all(np.abs(traj.qdd) <= a * 1.001)
        np.testing.assert_allclose(traj.qd[[0, -1]], 0, atol=1e-3)
        # q, qd and qdd belong together
        mid = (traj.qd[1:] + traj.qd[:-1]) / 2 * DT
        np.testing.assert_allclose(traj.q[0] + np.cumsum(mid, axis=0), traj.q[1:], atol=2e-3)
        np.testing.assert_allclose(np.diff(traj.q, axis=0) / DT, (traj.qd[1:] + traj.qd[:-1]) / 2,
                                   atol=0.15)


def test_check_rejects_bad_trajectories(planned, cfg):
    robot, tasks = planned
    task = tasks["A+"]
    traj, (v, a) = task.plans["PREGRASP"], task._limits(False)
    c = task.checker
    c.set_object_pose(task.scene.object_pos, task.scene.object_R)
    none = (0.0, np.zeros(3))
    assert check(traj, c, robot, none, v, a) == ""
    assert "limit" in check(traj, c, robot, none, v * 0.5, a)
    assert "torque" in check(traj, c, robot, (30.0, np.zeros(3)), v, a)
    c.set_object_pose(robot.fk(traj.q[len(traj.q) // 2])[0], np.eye(3))
    assert "too close" in check(traj, c, robot, none, v, a)


def test_failed_optimisation_falls_back_to_a_plus(cfg):
    """One IPOPT iteration is not enough: the result must be exactly method A+, and the time
    spent on the failed attempt must be counted."""
    broken = copy.deepcopy(cfg)
    broken["trajopt"]["ipopt"].update(max_iter=1)
    scene = sample_scene(cfg, 906, stage=2)
    model = build_model(scene, cfg)
    robot = RobotModel(model, cfg)
    plans = {}
    for method, c in (("A+", cfg), ("B", broken)):
        task = PickPlaceTask(Simulation(model, robot, c), robot, scene, c, 2, method,
                             TrajectoryOptimizer(model, c))
        task._plan()
        plans[method] = task
    info = plans["B"].motion_info["TRANSPORT"]
    assert info["trajopt"]["failure"].startswith("solver")
    assert info["planning_time"] > info["trajopt"]["solve_time"] > 0
    for phase in ("PREGRASP", "TRANSPORT"):
        for k in ("t", "q", "qd", "qdd"):
            np.testing.assert_array_equal(getattr(plans["A+"].plans[phase], k),
                                          getattr(plans["B"].plans[phase], k))


def test_smoothness_counts_the_jumps_at_both_ends(robot):
    """Trapezoid with acceleration a: jumps of a, a, a, a."""
    v, a = 0.5 * robot.v_max, 0.5 * robot.a_max
    path = np.array([robot.home_q, robot.home_q + [0.9, 0, 0, 0, 0, 0, 0]])
    traj = time_optimal(build_pieces(path, [])[0], v, a, DT)
    assert motion_metrics(traj)["smoothness"] == pytest.approx(4 * a[0], rel=0.05)
