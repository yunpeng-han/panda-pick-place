"""Sphere approximation of convex shapes for the trajectory optimiser.

Every link is covered by spheres. A sphere centre c inside the shape, at depth d(c) below its
surface, gets the radius d(c) + bulge, so no sphere sticks out by more than `bulge`. Greedy
set cover then picks as few centres as possible until every surface point is at most `gap`
outside the nearest sphere. The two numbers approximately bound the distance error on both
sides (measured by scripts/fit_spheres.py):

    distance to the shape - bulge  <=  distance to the spheres  <=  distance to the shape + gap

Smaller values mean more spheres. A too conservative model (large bulge) closes narrow
passages that the arm really fits through; a gap means the final check with the real meshes
is needed, which is done in any case.
"""

import mujoco
import numpy as np


def directions(n):
    """n nearly evenly spread unit vectors (Fibonacci sphere)."""
    i = np.arange(n) + 0.5
    phi, z = np.pi * (1 + 5**0.5) * i, 1 - 2 * i / n
    r = np.sqrt(1 - z**2)
    return np.stack([r * np.cos(phi), r * np.sin(phi), z], axis=1)


def hull_planes(vertices, n=3000):
    """Convex hull as half spaces d x <= h: tangent planes in n directions, plus the axes."""
    d = np.vstack([directions(n), np.eye(3), -np.eye(3)])
    return d, (d @ vertices.T).max(1)


def cover(hulls, bulge, gap, spacing):
    """Spheres (centres, radii) for the union of convex hulls, each an array of vertices."""
    centres, depths, surface = [], [], []
    for vertices in hulls:
        d, h = hull_planes(vertices)
        lo, hi = vertices.min(0), vertices.max(0)
        axes = [np.linspace(a, b, max(3, int(np.ceil((b - a) / spacing)) + 1)) for a, b in zip(lo, hi)]
        grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        depth = np.min(h - grid @ d.T, axis=1)
        inside = depth > 0
        centres.append(grid[inside])
        depths.append(depth[inside])
        mid = (lo + hi) / 2  # surface points: rays from the middle to the first plane
        rays = directions(1500)
        rate = rays @ d.T
        reach = np.where(rate > 1e-9, (h - d @ mid) / np.maximum(rate, 1e-9), np.inf).min(1)
        surface.append(mid + rays * reach[:, None])
        surface.append(vertices)
    centres, radii = np.vstack(centres), np.concatenate(depths) + bulge
    surface = np.vstack(surface)
    covers = np.linalg.norm(surface[:, None] - centres[None], axis=2) <= radii + gap
    if not covers.any(1).all():
        raise ValueError("some surface points cannot be covered: use a finer spacing or larger gap")
    chosen, open_points = [], np.ones(len(surface), bool)
    while open_points.any():
        best = int(covers[open_points].sum(0).argmax())
        chosen.append(best)
        open_points &= ~covers[:, best]
    return centres[chosen], radii[chosen]


def collision_hulls(model, body):
    """Vertices, in the body frame, of every colliding geom of a body."""
    hulls = []
    for g in range(model.ngeom):
        if model.geom_bodyid[g] != model.body(body).id or model.geom_contype[g] == 0:
            continue
        if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh = model.geom_dataid[g]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            v = model.mesh_vert[start:start + count].astype(float)
        else:  # box
            v = model.geom_size[g] * np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1)
                                               for z in (-1, 1)])
        R = np.empty(9)
        mujoco.mju_quat2Mat(R, model.geom_quat[g])
        hulls.append(v @ R.reshape(3, 3).T + model.geom_pos[g])
    return hulls


def box_spheres(size, bulge, gap):
    """Spheres for a box centred at the origin."""
    half = np.asarray(size) / 2
    corners = half * np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
    return cover([corners], bulge, gap, spacing=0.004)
