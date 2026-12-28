import numpy as np

from panda_pp import ik
from panda_pp.collision import CollisionChecker
from panda_pp.grasp import fits_gripper, grasp_candidates
from panda_pp.robot import RobotModel, rot_z
from panda_pp.scene import Box, Scene, build_model, footprints_overlap, sample_scene


def test_overlap_test():
    a = Box(np.array([0.1, 0.1, 0.1]), np.zeros(3), 0.0)
    beside = Box(np.array([0.1, 0.1, 0.1]), np.array([0.12, 0, 0]), 0.0)
    assert not footprints_overlap(a, beside) and footprints_overlap(a, beside, gap=0.03)
    # The circles around the boxes overlap, but the boxes only do when one is turned.
    diagonal = np.array([0.115, 0, 0])
    assert not footprints_overlap(a, Box(a.size, diagonal, 0.0))
    assert footprints_overlap(a, Box(a.size, diagonal, np.pi / 4))


def test_cluttered_scenes_are_reasonable(cfg):
    """All evaluation scenes of stage 2, without running a planner on them."""
    c, k = cfg["scene"], cfg["scene"]["cluttered"]
    for seed in range(1000, 1050):
        s = sample_scene(cfg, seed, stage=2)
        assert 1 <= len(s.obstacles) <= 3
        boxes = [Box(s.size, s.object_pos, s.object_yaw), Box(s.size, s.target_pos, s.target_yaw),
                 *s.obstacles]
        for i, a in enumerate(boxes):
            assert np.isclose(a.pos[2], a.size[2] / 2)  # stands on the table
            for b in boxes[:i]:
                assert not footprints_overlap(a, b, k["gap"] - 1e-9)
        for p in (s.object_pos, s.target_pos):
            assert c["x_range"][0] <= p[0] <= c["x_range"][1]
            assert c["y_range"][0] <= p[1] <= c["y_range"][1]
        model = build_model(s, cfg, cfg["collision"]["model_margin"])
        robot = RobotModel(model, cfg)
        checker = CollisionChecker(model, robot, cfg)
        checker.set_object_pose(s.object_pos, s.object_R)
        assert checker.is_free(robot.home_q)


def test_scenes_are_reproducible(cfg):
    a, b = (sample_scene(cfg, 905, stage=2) for _ in range(2))
    assert repr(a) == repr(b)
    assert repr(a) != repr(sample_scene(cfg, 906, stage=2))


def test_grasp_candidates_press_on_faces(cfg):
    size = np.array([0.05, 0.08, 0.10])
    grasps = grasp_candidates(size, cfg)
    assert len(grasps) == 8 and len({g.name for g in grasps}) == 8
    for g in grasps:
        finger_axis, approach = g.R_rel[:, 1], g.R_rel[:, 2]
        assert np.isclose(np.abs(finger_axis).max(), 1)  # normal to a face
        assert np.allclose(approach, [0, 0, -1])
        assert np.isclose(g.width, size[np.abs(finger_axis).argmax()])
        assert fits_gripper(g, cfg) == (g.width < 0.07)
        # object_in_tcp is the inverse of tcp_pose
        p, R = g.tcp_pose(np.array([0.5, 0.1, 0.05]), rot_z(0.3))
        p_rel, R_rel = g.object_in_tcp()
        assert np.allclose(p + R @ p_rel, [0.5, 0.1, 0.05]) and np.allclose(R @ R_rel, rot_z(0.3))


def test_every_grasp_candidate_is_possible_without_obstacles(cfg):
    """Without obstacles, no candidate may be ruled out by its own geometry."""
    rng = np.random.default_rng(0)
    for size in ([0.04, 0.06, 0.05], [0.05, 0.06, 0.075], [0.06, 0.065, 0.10]):
        size, pos = np.array(size), np.array([0.5, 0.0, size[2] / 2])
        scene = Scene(0, size, 0.1, pos, 0.0, pos + [0, 0.3, 0], 0.0)
        model = build_model(scene, cfg, cfg["collision"]["model_margin"])
        robot = RobotModel(model, cfg)
        checker = CollisionChecker(model, robot, cfg)
        for g in grasp_candidates(size, cfg):
            solutions = ik.solve_multi(robot, *g.tcp_pose(pos, np.eye(3)), robot.home_q, cfg, rng)
            assert solutions
            checker.set_object_pose(pos, np.eye(3))
            assert any(checker.is_free(q, "line") for q in solutions), (g.name, "open")
            checker.attach_object(*g.object_in_tcp(), g.width)
            assert any(checker.is_free(q, "line") for q in solutions), (g.name, "closed")
