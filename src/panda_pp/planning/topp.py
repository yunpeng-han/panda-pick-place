"""Time parametrisation of piecewise-linear paths with rounded corners.

1. Corners. A polyline can only be followed without stopping if its corners are rounded. Each
   corner is replaced by a parabola that starts and ends a distance r from it. With d1, d2
   the unit directions of the two edges and s the length along the path,

       q(s) = P - r d1 + s d1 + s^2 (d2 - d1) / (4 r),   0 <= s <= 2 r

   which joins the edges with matching tangents. If the parabola collides, r is halved; if
   even the smallest one collides, the arm stops at that corner.

2. Timing. Along such a path q' and q'' are known, and with x = sd^2, u = sdd

       qd = q' sqrt(x),   qdd = q' u + q'' x,   dx/ds = 2 u

   so the acceleration limits are linear in (x, u), and the velocity limits only bound x.
   This is solved with the two passes of TOPP-RA (Pham and Pham, 2018):
     backward  beta_i = the largest x at grid point i from which the end can still be reached
               at rest without violating a limit,
     forward   from x_0 = 0 always take the largest u that keeps x_{i+1} <= beta_{i+1}.
   The result is the fastest motion along the path, up to the grid resolution.

   On each grid interval u is constant, q'' is constant and x and q' are linear in s, so qdd
   is linear in s as well. Enforcing the acceleration limits at both ends of the interval
   therefore enforces them everywhere in between.
"""

from dataclasses import dataclass

import numpy as np

from . import Trajectory


@dataclass
class Piece:
    """q(s) = q0 + tangent s + curvature s^2 / 2 for 0 <= s <= length."""
    q0: np.ndarray
    tangent: np.ndarray
    curvature: np.ndarray
    length: float

    def __call__(self, s):
        s = np.asarray(s, float)[..., None]
        return self.q0 + s * self.tangent + 0.5 * s**2 * self.curvature


def corner_piece(before, corner, after, r):
    d1 = (corner - before) / np.linalg.norm(corner - before)
    d2 = (after - corner) / np.linalg.norm(after - corner)
    return Piece(corner - r * d1, d1, (d2 - d1) / (2 * r), 2 * r)


def round_corners(path, is_free, max_radius, halvings, step):
    """Radius for every inner waypoint; 0 means the arm has to stop there."""
    lengths = np.linalg.norm(np.diff(path, axis=0), axis=1)
    radii = []
    for i in range(1, len(path) - 1):
        r = min(max_radius, 0.5 * lengths[i - 1], 0.5 * lengths[i])  # neighbours never overlap
        for _ in range(halvings + 1):
            piece = corner_piece(path[i - 1], path[i], path[i + 1], r)
            if all(map(is_free, piece(np.linspace(0, 2 * r, int(np.ceil(2 * r / step)) + 1)))):
                break
            r /= 2
        else:
            r = 0.0
        radii.append(r)
    return np.array(radii)


def build_pieces(path, radii):
    """Lists of pieces, one list per section between two stops."""
    sections, pieces, start = [], [], path[0]
    for i in range(1, len(path)):
        r = radii[i - 1] if i < len(path) - 1 else 0.0
        d = path[i] - path[i - 1]
        d = d / np.linalg.norm(d)
        end = path[i] - r * d
        length = np.linalg.norm(end - start)
        if length > 1e-9:
            pieces.append(Piece(start, d, np.zeros_like(d), length))
        if r > 0:
            pieces.append(corner_piece(path[i - 1], path[i], path[i + 1], r))
            start = pieces[-1](2 * r)
        else:
            sections.append(pieces)
            pieces, start = [], path[i]
    return sections


def time_optimal(pieces, v_max, a_max, dt, ds=0.01) -> Trajectory:
    """Fastest rest-to-rest motion along the pieces, sampled every dt."""
    v_max, a_max = v_max * (1 - 1e-4), a_max * (1 - 1e-4)  # margin for rounding errors
    q0, ta, tb, c, h = [], [], [], [], []  # per interval: start, q' at both ends, q'', length
    for p in pieces:
        n = max(2, int(np.ceil(p.length / ds)))
        s = np.linspace(0, p.length, n + 1)
        tangent = p.tangent + s[:, None] * p.curvature
        q0.append(p(s[:-1]))
        ta.append(tangent[:-1])
        tb.append(tangent[1:])
        c.append(np.tile(p.curvature, (n, 1)))
        h.append(np.full(n, p.length / n))
    q0, ta, tb, c, h = np.vstack(q0), np.vstack(ta), np.vstack(tb), np.vstack(c), np.concatenate(h)
    n = len(h)

    # Velocity: |q'| and x both take their maximum over an interval at one of its ends (q' and
    # x are linear in s). Bounding x at both ends by the larger |q'| covers the inside too.
    steepest = np.maximum(np.maximum(np.abs(ta), np.abs(tb)), 1e-9)
    bound = ((v_max / steepest) ** 2).min(1)
    x_max = np.minimum(np.r_[bound, np.inf], np.r_[np.inf, bound])

    # All limits of interval i as P u + R x <= B: acceleration at its start (q' u + q'' x),
    # acceleration at its end (same with x + 2 h u), and 0 <= x + 2 h u <= beta_{i+1}.
    tb2 = tb + 2 * h[:, None] * c
    P = np.hstack([ta, -ta, tb2, -tb2, 2 * h[:, None], -2 * h[:, None]])
    R = np.hstack([c, -c, c, -c, np.ones((n, 1)), -np.ones((n, 1))])
    B = np.hstack([np.tile(a_max, (n, 4)), np.zeros((n, 2))])
    NEXT = 4 * ta.shape[1]  # column of the constraint x + 2 h u <= beta_{i+1}

    beta = np.zeros(n + 1)
    for i in range(n - 1, -1, -1):
        B[i, NEXT] = beta[i + 1]
        p, r, b = P[i], R[i], B[i]
        up, lo = p > 1e-9, p < -1e-9
        # Eliminate u: every lower bound (b - r x) / p must stay below every upper bound.
        slope = (r[up] / p[up])[:, None] - (r[lo] / p[lo])[None]
        room = (b[up] / p[up])[:, None] - (b[lo] / p[lo])[None]
        flat = ~(up | lo) & (r > 0)
        x = min(x_max[i], (b[flat] / r[flat]).min(initial=np.inf))
        positive = slope > 1e-12
        beta[i] = max(0.0, min(x, (room[positive] / slope[positive]).min(initial=np.inf)))

    x, u = np.zeros(n + 1), np.zeros(n)
    for i in range(n):
        p = P[i]
        up = p > 1e-9
        u[i] = ((B[i, up] - R[i, up] * x[i]) / p[up]).min()
        x[i + 1] = max(0.0, x[i] + 2 * h[i] * u[i])
    x[n] = 0.0

    sd = np.sqrt(x)
    durations = 2 * h / (sd[:-1] + sd[1:])
    knots = np.r_[0, np.cumsum(durations)]
    steps = int(np.ceil(knots[-1] / dt))
    stretch = steps * dt / knots[-1]  # >= 1, so that the end falls on a sample
    t = np.arange(steps + 1) * dt / stretch
    i = np.clip(np.searchsorted(knots, t, side="right") - 1, 0, n - 1)
    tau = np.minimum(t - knots[i], durations[i])
    s = sd[i] * tau + 0.5 * u[i] * tau**2
    speed = np.maximum(sd[i] + u[i] * tau, 0.0)
    tangent = ta[i] + s[:, None] * c[i]
    q = q0[i] + s[:, None] * ta[i] + 0.5 * s[:, None] ** 2 * c[i]
    qd = tangent * speed[:, None] / stretch
    qdd = (c[i] * speed[:, None] ** 2 + tangent * u[i, None]) / stretch**2
    last = pieces[-1]
    q[-1], qd[-1] = last(last.length), 0.0
    return Trajectory(np.arange(steps + 1) * dt, q, qd, qdd)


def concatenate(parts) -> Trajectory:
    """Join motions that end and start at rest in the same configuration."""
    t, offset = [parts[0].t], parts[0].duration
    for p in parts[1:]:
        t.append(p.t[1:] + offset)
        offset += p.duration
    rest = [[getattr(p, k)[1:] for p in parts[1:]] for k in ("q", "qd", "qdd")]
    first = parts[0]
    return Trajectory(np.concatenate(t), *(np.vstack([getattr(first, k), *r])
                                           for k, r in zip(("q", "qd", "qdd"), rest)))
