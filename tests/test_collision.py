import mujoco
import numpy as np
import pytest

from panda_pp import ik
from panda_pp.grasp import top_grasp

FAR = np.array([0.5, 0.4, 0.025])  # object position away from the tested configurations


@pytest.fixture
def checker(checker):
    checker.set_object_pose(FAR, np.eye(3))
    return checker


def tcp_down_at(robot, cfg, p):
    """Configuration with the hand pointing down and the TCP at p."""
    _, R = robot.fk(robot.home_q)
    res = ik.solve(robot, np.array(p), R, robot.home_q, cfg)
    assert res.success
    return res.q


def test_known_free(robot, cfg, checker):
    assert checker.collisions(robot.home_q) == set()
    assert checker.is_free(tcp_down_at(robot, cfg, [0.5, 0, 0.02]), "line")  # fingertips 1 cm up


def test_hand_in_table(robot, cfg, checker):
    for mode in ("plan", "verify", "line"):
        assert "left_finger-table" in checker.collisions(
            tcp_down_at(robot, cfg, [0.5, 0, -0.02]), mode)


def test_self_collision(robot, checker):
    # Elbow and wrist fully folded: the hand hits the arm.
    hit = checker.collisions(np.array([0, 0, 0, -3.0, 0, 0.1, 0]), "line")
    assert hit and all("link" in pair and "table" not in pair for pair in hit)


def test_required_distance_depends_on_the_mode(robot, cfg, checker):
    """Fingertips (9 mm below the TCP) at known heights above the table."""
    tip = 0.0584 + 0.0538 - 0.1034  # finger body offset + mesh length - TCP offset
    for height, free in ((0.0245, {"plan", "verify", "line"}), (0.0210, {"verify", "line"}),
                         (0.0150, {"line"}), (0.0010, set())):
        q = tcp_down_at(robot, cfg, [0.5, 0, height + tip])
        assert {m for m in ("plan", "verify", "line") if checker.is_free(q, m)} == free, height


def test_fingers_near_standing_object(robot, cfg, checker):
    """Large motions keep away from a standing object. Straight segments may touch it with
    the fingers, but not with the hand."""
    checker.set_object_pose(np.array([0.5, 0.04, 0.025]), np.eye(3))
    q = tcp_down_at(robot, cfg, [0.5, 0, 0.025])
    assert any("object" in pair for pair in checker.collisions(q))
    assert checker.is_free(q, "line")
    checker.set_object_pose(np.array([0.5, 0.0, 0.09]), np.eye(3))  # reaches into the palm
    assert "hand-object" in checker.collisions(q, "line")


def test_attached_object_moves_with_the_arm(robot, cfg, checker, scene):
    grasp = top_grasp(scene.size)
    checker.attach_object(*grasp.object_in_tcp(), grasp.width)
    high = tcp_down_at(robot, cfg, [0.5, 0, 0.10])
    low = tcp_down_at(robot, cfg, [0.5, 0, 0.015])  # object bottom 1 cm below the table top
    assert checker.is_free(high)
    assert "object-table" in checker.collisions(low)
    assert checker.is_free(low, "line")  # setting the object down


def test_attached_object_collides_with_obstacle(robot, cfg, cluttered, cluttered_checker):
    """Object inside an obstacle, fingers above it: only the held object can notice."""
    top = cluttered.obstacles[0]
    grasp = top_grasp(cluttered.size)
    above = top.pos + [0, 0, top.size[2] / 2 + cluttered.size[2] / 2 - 0.005]
    q = tcp_down_at(robot, cfg, above)
    assert not any("object" in p and "obstacle" in p for p in cluttered_checker.collisions(q))
    cluttered_checker.attach_object(*grasp.object_in_tcp(), grasp.width)
    assert "object-obstacle0" in cluttered_checker.collisions(q)


def test_path_check_finds_collision_between_free_ends(robot, cfg, checker):
    """Both ends are free, the object stands in between. The joint-space line bulges
    outwards, so the TCP passes y = 0 at x = 0.55, not at 0.5."""
    a, b = (tcp_down_at(robot, cfg, [0.5, y, 0.04]) for y in (-0.25, 0.25))
    checker.set_object_pose(np.array([0.55, 0.0, 0.025]), np.eye(3))
    assert checker.is_free(a) and checker.is_free(b)
    assert checker.path_collisions([a, b])
    assert not checker.edge_free(a, b)


def closest_points_distance(p1, R1, h1, p2, R2, h2):
    """Distance of two boxes by alternating projections, independent of MuJoCo."""
    x = p1
    for _ in range(5000):
        y = p2 + R2 @ np.clip(R2.T @ (x - p2), -h2, h2)
        x_new = p1 + R1 @ np.clip(R1.T @ (y - p1), -h1, h1)
        if np.linalg.norm(x_new - x) < 1e-10:
            break
        x = x_new
    return np.linalg.norm(x_new - y)


def test_box_distances_are_complete_and_exact(cluttered, cluttered_checker, rng):
    """No pair of boxes closer than the margin may be missed, whatever their orientation."""
    c, m = cluttered_checker, cluttered_checker.model
    d, obstacle = mujoco.MjData(m), cluttered.obstacles[0]
    obj, obs = m.body("object").id, m.body("obstacle0").id
    pair, checked = {m.geom("object").id, m.geom("obstacle0").id}, 0
    while checked < 300:
        quat = rng.normal(size=4)
        d.qpos[c.object_qadr:c.object_qadr + 3] = (
            obstacle.pos + rng.uniform(-1, 1, 3) * (obstacle.size / 2 + 0.09))
        d.qpos[c.object_qadr + 3:c.object_qadr + 7] = quat / np.linalg.norm(quat)
        mujoco.mj_kinematics(m, d)
        poses = [(d.xpos[b], d.xmat[b].reshape(3, 3)) for b in (obj, obs)]
        true = closest_points_distance(*poses[0], cluttered.size / 2, *poses[1], obstacle.size / 2)
        if not 0.0005 < true < 0.0295:
            continue
        checked += 1
        mujoco.mj_collision(m, d)
        found = [con.dist for con in d.contact if {con.geom1, con.geom2} == pair]
        assert found, f"missed a pair {true * 1e3:.1f} mm apart"
        assert min(found) == pytest.approx(true, abs=0.0003)
