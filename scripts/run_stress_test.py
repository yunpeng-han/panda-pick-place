"""Tracking test with trajectories that really use the full acceleration limit.

    python scripts/run_stress_test.py [--accel-scale 0.5] [--set control.kp=[...] ...]

Two kinds of trajectories, generated from the development seeds:
  limit  every joint switches between +a_max and -a_max, each with its own period, so that it
         also reaches its velocity limit. The signs are the combination that pushes the hand
         furthest off its path. This is harsher than anything a planner produces.
  sync   short quintic point-to-point motions, limited by the acceleration of one joint.

Each one runs with an empty gripper and with the heaviest object of the scenes, and with the
controller's M and qfrc_bias multiplied by 0.9, 1.0 and 1.1.
"""

import argparse
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor

import mujoco
import numpy as np

from panda_pp import ROOT, load_config
from panda_pp.collision import FINGER_OBJECT, OBJECT_TABLE, CollisionChecker
from panda_pp.planning import Trajectory
from panda_pp.planning.time_param import LinePath, parametrize
from panda_pp.robot import RobotModel
from panda_pp.scene import Scene, build_model
from panda_pp.sim import HAND_BOX, Simulation

DEV_SEEDS = range(900, 920)
# Trajectories of each kind per seed. The gains were tuned on set 0; set 1 is new.
PER_KIND = {0: 3, 1: 5}
SIZE = np.array([0.09, 0.06, 0.10])          # largest object, held across its 6 cm side
MASS = 0.27                                  # kg, the heaviest object of the scenes
OBJECT_IN_TCP = np.array([0.0, 0.0, 0.03])   # held 2 cm below its top, the higher grasp
R_OBJECT = np.diag([1.0, -1.0, -1.0])
SIGNS = np.array(list(itertools.product((-1.0, 1.0), repeat=7)))
KP_REF = np.array([600.0, 600, 600, 600, 250, 150, 50])  # only ranks the sign combinations


def worst_signs(robot, data, q, a):
    """Signs of the accelerations whose torque M qdd displaces the hand the most."""
    m = robot.model
    data.qpos[robot.qadr] = q
    mujoco.mj_forward(m, data)
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, data, M)
    err = (SIGNS * a) @ M[np.ix_(robot.dadr, robot.dadr)] / KP_REF
    J, (_, R) = robot.jacobian(q), robot.fk(q)
    lin, ang = err @ J[:3].T, err @ J[3:].T
    shift = lin[:, None] + np.cross(ang[:, None], (HAND_BOX @ R.T)[None])
    return SIGNS[np.linalg.norm(shift, axis=2).max(1).argmax()]


def limit_trajectory(q0, signs, v, a, dt, duration=2.0):
    """Every joint repeats the acceleration pattern + - - + with segments of length v/a: it
    accelerates to v, stops, accelerates to -v, stops where it started."""
    t = np.arange(int(round(duration / dt)) + 1) * dt
    q, qd, qdd = (np.zeros((len(t), 7)) for _ in range(3))
    for j in range(7):
        h = v[j] / a[j]
        cycles = np.floor(duration / (4 * h))
        x = t / h
        k = np.floor(x + 1e-9)
        u, k4 = x - k, k.astype(int) % 4
        active = k < 4 * cycles
        qdd[:, j] = np.choose(k4, [1, -1, -1, 1]) * a[j] * active
        qd[:, j] = np.choose(k4, [u, 1 - u, -u, u - 1]) * v[j] * active
        q[:, j] = np.choose(k4, [u**2 / 2, 0.5 + u - u**2 / 2, 1 - u**2 / 2,
                                 0.5 - u + u**2 / 2]) * v[j] * h * active
    return Trajectory(t, q0 + signs * q, signs * qd, signs * qdd)


def sync_trajectory(q0, rng, v, a, dt):
    direction = rng.normal(size=7)
    dq = direction / np.max(np.abs(direction) * a / v**2) * 1.64 * 0.8  # acceleration-limited
    return parametrize(LinePath(q0, q0 + dq), v, a, dt)


def make_trajectories(robot, checker, seed, scale, dt, which):
    """Trajectories in the workspace with the hand roughly down, free of collisions.

    They depend only on the seed and the limits, not on the controller."""
    rng = np.random.default_rng(seed if which == 0 else [seed, which])
    data, n = mujoco.MjData(robot.model), PER_KIND[which]
    v, a = 0.5 * robot.v_max, scale * robot.a_max
    out = []
    while len(out) < 2 * n:
        q0 = rng.uniform(robot.q_min, robot.q_max)
        p, R = robot.fk(q0)
        if not (0.3 < np.hypot(*p[:2]) < 0.75 and 0.1 < p[2] < 0.6 and R[2, 2] < -0.7):
            continue
        kind = "limit" if len(out) < n else "sync"
        if kind == "limit":
            traj = limit_trajectory(q0, worst_signs(robot, data, q0, a), v, a, dt)
        else:
            traj = sync_trajectory(q0, rng, v, a, dt)
        if robot.within_limits(traj.q, 0.05) and all(map(checker.is_free, traj.q[::20])):
            out.append((kind, traj))
    return out


def run_seed(job):
    seed, loaded, model_scale, accel_scale, overrides, which = job
    cfg = load_config(overrides=[*overrides, f"control.model_scale={model_scale}"])
    far = np.array([0.0, 0.6, SIZE[2] / 2])  # the object waits here when the gripper is empty
    model = build_model(Scene(seed, SIZE, MASS, far, 0.0, far, 0.0), cfg)
    robot = RobotModel(model, cfg)
    cfg["collision"].update(d_safe=0.0, plan_buffer=0.0)  # these motions only must not collide
    checker = CollisionChecker(model, robot, cfg)
    checker.attach_object(OBJECT_IN_TCP, R_OBJECT, SIZE[1])
    rows = []
    trajectories = make_trajectories(robot, checker, seed, accel_scale, model.opt.timestep, which)
    for kind, traj in trajectories:
        sim = Simulation(model, robot, cfg)
        sim.q_des = traj.q[0].copy()
        sim.data.qpos[robot.qadr] = traj.q[0]
        if loaded:
            p, R = robot.fk(traj.q[0])
            adr, quat = model.joint("object_free").qposadr[0], np.empty(4)
            mujoco.mju_mat2Quat(quat, (R @ R_OBJECT).ravel())
            sim.data.qpos[adr:adr + 7] = [*(p + R @ OBJECT_IN_TCP), *quat]
            sim.data.qpos[robot.finger_qadr] = SIZE[1] / 2
            sim.grip_force = sim.gripper.close
        allowed = {FINGER_OBJECT, OBJECT_TABLE}
        sim.hold(0.5, "HOLD", allowed)
        start = sim.object_in_tcp()
        sim.follow(traj, "MOVE", allowed)
        sim.hold(0.3, "MOVE", allowed)
        tr = sim.tracking(arm_period=0.002)
        ratio = np.abs(tr["tau"]) / robot.tau_max
        rows.append({
            "seed": seed, "set": which, "kind": kind, "loaded": loaded, "model_scale": model_scale,
            "accel_used": float((np.abs(traj.qdd) / robot.a_max).max()),
            "joints_at_limit": int(((np.abs(traj.qdd) / robot.a_max).max(0)
                                    > 0.99 * accel_scale).sum()),
            "arm_deviation_mm": float(tr["arm_dev"].max() * 1e3),
            "tcp_error_mm": float(tr["tcp_err"].max() * 1e3),
            "torque_ratio": float(ratio.max()),
            "saturated_steps": int((ratio >= 1 - 1e-9).any(axis=1).sum()),
            "slip_mm": float(np.linalg.norm(sim.object_in_tcp() - start) * 1e3) if loaded else 0.0,
            "unexpected_contacts": len(sim.unexpected),
        })
    return rows


def run(accel_scale=0.5, overrides=(), workers=12, seeds=DEV_SEEDS, sets=(0,),
        pool=None):
    jobs = [(s, load, ms, accel_scale, tuple(overrides), which) for which in sets
            for load in (False, True) for ms in (0.9, 1.0, 1.1) for s in seeds]
    if pool is not None:
        return [r for rows in pool.map(run_seed, jobs) for r in rows]
    with ProcessPoolExecutor(workers) as own:
        return [r for rows in own.map(run_seed, jobs) for r in rows]


def table(rows):
    lines = ["| gripper | model scale | trajectories | runs | arm deviation max [mm] | mean [mm] "
             "| TCP error max [mm] | max torque / limit | saturated steps | slip max [mm] |",
             "|" + "---|" * 10]
    for load in (False, True):
        for ms in (0.9, 1.0, 1.1):
            for kind in ("limit", "sync"):
                x = [r for r in rows
                     if (r["loaded"], r["model_scale"], r["kind"]) == (load, ms, kind)]

                def col(key):
                    return np.array([r[key] for r in x])

                dev = col("arm_deviation_mm")
                lines.append(
                    f"| {'0.27 kg' if load else 'empty'} | {ms} | {kind} | {len(x)} "
                    f"| {dev.max():.2f} | {dev.mean():.2f} | {col('tcp_error_mm').max():.2f} "
                    f"| {col('torque_ratio').max():.2f} | {col('saturated_steps').sum()} "
                    f"| {col('slip_mm').max():.2f} |")
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--accel-scale", type=float, default=0.5)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count()))
    ap.add_argument("--out", default=str(ROOT / "results" / "control"))
    args = ap.parse_args()
    rows = run(args.accel_scale, args.set, args.workers, sets=(0, 1))
    os.makedirs(args.out, exist_ok=True)
    text = table(rows)
    worst = max(r["arm_deviation_mm"] for r in rows)
    text += (f"\nLargest arm deviation: {worst:.2f} mm in {len(rows)} runs. "
             f"Acceleration used: {min(r['accel_used'] for r in rows):.3f} to "
             f"{max(r['accel_used'] for r in rows):.3f} of the limit.\n")
    with open(os.path.join(args.out, "stress_test.md"), "w") as f:
        f.write(text)
    with open(os.path.join(args.out, "stress_test.json"), "w") as f:
        json.dump(rows, f)
    print(text)


if __name__ == "__main__":
    main()
