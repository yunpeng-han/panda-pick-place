"""Time parametrisation: turns a geometric path q(s), s in [0, 1], into a trajectory.

The path is followed with the quintic time law

    s(u) = 10 u^3 - 15 u^4 + 6 u^5,   u = t / T

which starts and ends with zero velocity and zero acceleration. By the chain rule

    qd  = q'(s) sd
    qdd = q''(s) sd^2 + q'(s) sdd

Stretching the duration by T divides qd by T and qdd by T^2. So it is enough to evaluate the
profile once with T = 1 and read off the shortest admissible duration:

    T = max( max |qd| / v_max,  sqrt( max |qdd| / a_max ) )

For a straight joint-space line this gives the known peaks 1.875 dq/T and 5.77 dq/T^2.
"""

import numpy as np

from . import Trajectory

PEAK_SPEED = 1.875  # max of ds/du for the quintic law


def quintic(u):
    s = u**3 * (10 - 15 * u + 6 * u**2)
    ds = 30 * u**2 * (1 - u) ** 2
    dds = 60 * u * (1 - u) * (1 - 2 * u)
    return s, ds, dds


class LinePath:
    """Straight line in joint space: all joints start and stop together."""

    def __init__(self, q0, q1):
        self.q0, self.dq = np.asarray(q0, float), np.asarray(q1, float) - q0

    def __call__(self, s):
        s = np.asarray(s)[:, None]
        return self.q0 + s * self.dq, np.tile(self.dq, (len(s), 1)), np.zeros((len(s), 7))


class SplinePath:
    """Natural cubic spline through equally spaced waypoints (C2, so qdd is continuous).

    The second derivatives M_i at the knots follow from C1 continuity:
        M_{i-1} + 4 M_i + M_{i+1} = 6 (y_{i-1} - 2 y_i + y_{i+1}) / h^2,   M_0 = M_n = 0
    """

    def __init__(self, waypoints):
        self.y = np.asarray(waypoints, float)
        n = len(self.y) - 1
        self.h = 1.0 / n
        A = np.eye(n + 1)
        rhs = np.zeros_like(self.y)
        for i in range(1, n):
            A[i, i - 1:i + 2] = 1, 4, 1
            rhs[i] = 6 * (self.y[i - 1] - 2 * self.y[i] + self.y[i + 1]) / self.h**2
        self.M = np.linalg.solve(A, rhs)

    def __call__(self, s):
        s, h = np.asarray(s), self.h
        i = np.clip((s / h).astype(int), 0, len(self.y) - 2)
        b = (s / h - i)[:, None]
        a = 1 - b
        y0, y1, M0, M1 = self.y[i], self.y[i + 1], self.M[i], self.M[i + 1]
        q = a * y0 + b * y1 + h**2 / 6 * ((a**3 - a) * M0 + (b**3 - b) * M1)
        dq = (y1 - y0) / h + h / 6 * ((1 - 3 * a**2) * M0 + (3 * b**2 - 1) * M1)
        return q, dq, a * M0 + b * M1


def parametrize(path, v_max, a_max, dt, min_duration=0.0) -> Trajectory:
    """Fastest quintic timing of `path` within the limits, sampled every dt."""

    def profile(u, T):
        s, ds, dds = quintic(u)
        q, dq, ddq = path(s)
        qd = dq * ds[:, None] / T
        qdd = (ddq * ds[:, None] ** 2 + dq * dds[:, None]) / T**2
        return q, qd, qdd

    _, qd, qdd = profile(np.linspace(0, 1, 2001), 1.0)
    T = max(np.max(np.abs(qd) / v_max), np.sqrt(np.max(np.abs(qdd) / a_max)), min_duration, dt)
    n = int(np.ceil(T * (1 + 1e-6) / dt))  # rounding up keeps the limits satisfied
    q, qd, qdd = profile(np.linspace(0, 1, n + 1), n * dt)
    return Trajectory(np.arange(n + 1) * dt, q, qd, qdd)
