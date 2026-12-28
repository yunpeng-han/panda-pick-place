"""Cover the arm with spheres for the trajectory optimiser and measure how good the cover is.

    python scripts/fit_spheres.py [--bulge 0.006 --gap 0.003]

Writes models/panda_spheres.yaml and results/stage3/sphere_error.md. The error is
(distance from spheres) - (distance from the real collision mesh, by MuJoCo) to a box of the
size of an obstacle at random places around each link. Negative values are conservative."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np
import yaml

from panda_pp import ROOT, load_config
from panda_pp.planning.spheres import collision_hulls, cover, directions

BODIES = ["link2", "link3", "link4", "link5", "link6", "link7", "hand", "left_finger"]


def fit(job):
    body, bulge, gap = job
    model = mujoco.MjModel.from_xml_path(str(ROOT / "models" / "scene.xml"))
    centres, radii = cover(collision_hulls(model, body), bulge, gap, spacing=0.006)
    return body, np.column_stack([centres, radii])


def measure(job):
    """Error for boxes whose real distance to the link is below 6 cm."""
    body, spheres, samples = job
    hulls = collision_hulls(mujoco.MjModel.from_xml_path(str(ROOT / "models" / "scene.xml")), body)
    spec = mujoco.MjSpec()
    link = spec.worldbody.add_body(name="link")
    for i, v in enumerate(hulls):
        spec.add_mesh(name=f"m{i}", uservert=v.ravel())
        link.add_geom(type=mujoco.mjtGeom.mjGEOM_MESH, meshname=f"m{i}")
    half = np.array([0.05, 0.05, 0.12])
    corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half
    spec.add_mesh(name="box", uservert=corners.ravel())
    b = spec.worldbody.add_body(name="box")
    b.add_freejoint()
    b.add_geom(name="box", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="box", mass=1)
    model = spec.compile()
    data, rng, fromto = mujoco.MjData(model), np.random.default_rng(0), np.empty(6)
    middle = np.vstack(hulls).mean(0)
    errors = []
    while len(errors) < samples:
        quat = rng.normal(size=4)
        data.qpos[:3] = middle + directions(997)[rng.integers(997)] * rng.uniform(0.05, 0.35)
        data.qpos[3:] = quat / np.linalg.norm(quat)
        mujoco.mj_kinematics(model, data)
        box = model.geom("box").id
        true = min(mujoco.mj_geomDistance(model, data, g, box, 0.2, fromto) for g in range(len(hulls)))
        if not 0.001 < true < 0.06:
            continue
        R = data.xmat[model.body("box").id].reshape(3, 3)
        local = (spheres[:, :3] - data.xpos[model.body("box").id]) @ R
        outside = np.linalg.norm(np.maximum(np.abs(local) - half, 0), axis=1) - spheres[:, 3]
        errors.append(outside.min() - true)
    return body, np.array(errors) * 1e3


def main():
    c = load_config()["trajopt"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bulge", type=float, default=c["arm_bulge"])
    ap.add_argument("--gap", type=float, default=c["arm_gap"])
    ap.add_argument("--samples", type=int, default=2000)
    ap.add_argument("--dry-run", action="store_true", help="only print the table")
    args = ap.parse_args()
    with ProcessPoolExecutor(min(8, os.cpu_count())) as pool:
        spheres = dict(pool.map(fit, [(b, args.bulge, args.gap) for b in BODIES]))
        errors = dict(pool.map(measure, [(b, spheres[b], args.samples) for b in BODIES]))
    lines = [f"bulge {args.bulge * 1e3:.0f} mm, gap {args.gap * 1e3:.0f} mm", "",
             "| link | spheres | min [mm] | 5 % | median | 95 % | max [mm] |", "|" + "---|" * 7]
    for name, e in [*errors.items(), ("all", np.concatenate(list(errors.values())))]:
        n = len(spheres[name]) if name != "all" else sum(map(len, spheres.values()))
        lines.append(f"| {name} | {n} | {e.min():.1f} | " + " | ".join(
            f"{x:.1f}" for x in np.percentile(e, [5, 50, 95])) + f" | {e.max():.1f} |")
    text = "\n".join(lines) + "\n"
    print(text)
    if not args.dry_run:
        out = ROOT / "results" / "stage3"
        out.mkdir(parents=True, exist_ok=True)
        (out / "sphere_error.md").write_text(text)
        with open(ROOT / "models" / "panda_spheres.yaml", "w") as f:
            f.write("# Written by scripts/fit_spheres.py. Rows: x, y, z, radius in the link frame [m].\n")
            yaml.safe_dump({"spheres": {b: np.round(s, 5).tolist() for b, s in spheres.items()}},
                           f, default_flow_style=None, width=100)


if __name__ == "__main__":
    main()
