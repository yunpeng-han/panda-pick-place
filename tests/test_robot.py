import numpy as np

from panda_pp.robot import rotation_error

# Denavit-Hartenberg parameters (Craig's convention) a, d, alpha from the Franka
# documentation. The TCP is 0.1034 m beyond the flange, with the hand turned by -45 deg.
DH = [(0, 0.333, 0), (0, 0, -np.pi / 2), (0, 0.316, np.pi / 2), (0.0825, 0, np.pi / 2),
      (-0.0825, 0.384, -np.pi / 2), (0, 0, np.pi / 2), (0.088, 0, np.pi / 2)]


def dh_transform(a, d, alpha, theta):
    ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
    return np.array([[ct, -st, 0, a],
                     [st * ca, ct * ca, -sa, -d * sa],
                     [st * sa, ct * sa, ca, d * ca],
                     [0, 0, 0, 1]])


def test_fk_matches_official_dh_parameters(robot, rng):
    for q in rng.uniform(robot.q_min, robot.q_max, (200, 7)):
        T = np.eye(4)
        for (a, d, alpha), theta in zip(DH, q):
            T = T @ dh_transform(a, d, alpha, theta)
        T = T @ dh_transform(0, 0.107 + 0.1034, 0, -np.pi / 4)
        p, R = robot.fk(q)
        np.testing.assert_allclose(p, T[:3, 3], atol=1e-6)
        np.testing.assert_allclose(R, T[:3, :3], atol=1e-6)


def test_jacobian_matches_finite_differences(robot, rng):
    h = 1e-6
    for q in rng.uniform(robot.q_min, robot.q_max, (20, 7)):
        J, numeric = robot.jacobian(q), np.empty((6, 7))
        for i in range(7):
            dq = np.eye(7)[i] * h
            (p1, R1), (p0, R0) = robot.fk(q + dq), robot.fk(q - dq)
            numeric[:3, i] = (p1 - p0) / (2 * h)
            numeric[3:, i] = rotation_error(R1, R0) / (2 * h)
        np.testing.assert_allclose(J, numeric, atol=1e-5)
