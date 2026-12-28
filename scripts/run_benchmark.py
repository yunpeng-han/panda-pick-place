"""Run the pick-and-place task on a fixed set of scenes and write tables and plots.

    python scripts/run_benchmark.py --stage 2

Every scene is written to the results, failed ones with their reason. The results do not
depend on --workers, except for the planning times: use --workers 1 to measure those.
"""

import argparse
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np

from panda_pp import ROOT, load_config
from panda_pp.planning.trajopt import TrajectoryOptimizer
from panda_pp.plots import plot_error_summary, plot_stage2, plot_tracking
from panda_pp.robot import RobotModel
from panda_pp.scene import build_model, sample_scene
from panda_pp.sim import Simulation
from panda_pp.task import PickPlaceTask

# (metric, table header, format)
TRACKING = [
    ("max_tcp_error_free_mm", "TCP error, free [mm]", "{:.2f}"),
    ("max_tcp_error_line_mm", "TCP error, line [mm]", "{:.2f}"),
    ("max_arm_deviation_free_mm", "arm deviation, free [mm]", "{:.2f}"),
]
PLACEMENT = [
    ("place_error_mm", "place error [mm]", "{:.2f}"),
    ("tilt_deg", "tilt [deg]", "{:.2f}"),
    ("task_time_s", "task time [s]", "{:.1f}"),
]
COLUMNS = {
    1: PLACEMENT + TRACKING,
    2: [("obstacles", "obstacles", "{:d}"), ("attempts", "attempts", "{:d}"),
        ("grasp", "grasp", "{}")] + PLACEMENT + [
        ("min_clearance_mm", "min distance to obstacles [mm]", "{:.1f}"),
        ("max_arm_deviation_free_mm", "arm deviation [mm]", "{:.2f}"),
        ("rrt_iterations", "RRT iterations", "{:d}"),
        ("planning_time_s", "planning time [s]", "{:.2f}")],
}
MOVED = 1.0  # s; runs shorter than this never got past planning


def run_scene(seed, overrides=(), stage=1, method="A+"):
    cfg = load_config(overrides=overrides)
    scene = sample_scene(cfg, seed, stage)
    model = build_model(scene, cfg)
    robot = RobotModel(model, cfg)
    sim = Simulation(model, robot, cfg)
    optimizer = TrajectoryOptimizer(model, cfg) if method == "B" else None
    result = PickPlaceTask(sim, robot, scene, cfg, stage, method, optimizer).run()
    result.metrics["obstacles"] = len(scene.obstacles)
    keep = ("t", "phase", "q_err", "tcp_err")
    return result, {k: v[::10] for k, v in sim.tracking().items() if k in keep}


def write_csv(results, path, labels=None):
    """One row per run. Metrics that a run does not have, for example because it never got past
    planning, stay empty. labels: values of an extra first column "method"."""
    keys = list(dict.fromkeys(k for r in results for k in r.metrics if k != "max_joint_error_mrad"))
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([*(["method"] if labels else []), "seed", "success", "failed_in", "reason",
                    "failed_attempts", *keys, *(f"max_error_joint{i}_mrad" for i in range(1, 8))])
        for i, r in enumerate(results):
            values = [r.metrics.get(k, "") for k in keys]
            w.writerow([*([labels[i]] if labels else []), r.seed, r.success, r.failed_in, r.reason,
                        " | ".join(f"{s}: {why}" for s, why in r.attempts),
                        *(f"{v:.4f}" if isinstance(v, float) else v for v in values),
                        *(f"{e:.4f}" for e in r.metrics["max_joint_error_mrad"])])


def write_tables(results, out, stage):
    write_csv(results, out / "results.csv")
    columns = COLUMNS[stage]
    lines = ["| seed | result | " + " | ".join(c[1] for c in columns) + " | reason |",
             "|" + "---|" * (len(columns) + 3)]
    for r in results:
        moved = r.metrics["task_time_s"] > MOVED
        values = " | ".join(fmt.format(r.metrics[key])
                            if moved or key in ("obstacles", "attempts", "planning_time_s") else "-"
                            for key, _, fmt in columns)
        reason = f"{r.failed_in}: {r.reason}" if r.reason else "-"
        if r.success and r.attempts:
            reason = "retried after " + "; ".join(f"{s}: {why}" for s, why in r.attempts)
        lines.append(f"| {r.seed} | {'ok' if r.success else 'FAILED'} | {values} | {reason} |")
    (out / "results.md").write_text("\n".join(lines) + "\n")


def summarise(results, stage):
    moved = [r for r in results if r.metrics["task_time_s"] > MOVED]
    joint = np.array([r.metrics["max_joint_error_mrad"] for r in moved])
    summary = {
        "scenes": len(results),
        "successes": sum(r.success for r in results),
        "successes_first_attempt": sum(r.success and not r.attempts for r in results),
        "runs_with_unexpected_contact": sum("unexpected contact" in r.reason for r in results),
        "failures": {r.seed: f"{r.failed_in}: {r.reason}" for r in results if not r.success},
        "max_joint_error_mrad": np.round(joint.max(0), 3).tolist(),
    }
    for key, _, fmt in COLUMNS[stage]:
        if fmt != "{}":
            values = [r.metrics[key] for r in moved]
            summary[key] = {"mean": round(float(np.mean(values)), 3),
                            "min": round(float(np.min(values)), 3),
                            "max": round(float(np.max(values)), 3)}
    if stage > 1:
        def total(key):
            return int(sum(r.metrics[key] for r in moved))

        summary["scenes_with_blocked_direct_motion"] = sum(
            r.metrics["blocked_motions"] > 0 for r in moved)
        summary["corners"], summary["stops_at_corners"] = total("corners"), total("stops")
        summary["scenes_that_hit_the_time_limit"] = total("hit_time_limit")
        for key in ("grasp_time_s", "motion_time_s", "planning_time_s"):
            values = [r.metrics[key] for r in moved]
            summary[key] = {"mean": round(float(np.mean(values)), 3),
                            "p95": round(float(np.percentile(values, 95)), 3)}
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", type=int, choices=[1, 2], default=1)
    ap.add_argument("--workers", type=int, default=min(12, os.cpu_count()))
    ap.add_argument("--out", type=Path, help="default: results/stage<N>")
    args = ap.parse_args()

    seeds = load_config()["seeds"][f"stage{args.stage}"]
    seeds = range(seeds["start"], seeds["start"] + seeds["count"])
    out = args.out or ROOT / "results" / f"stage{args.stage}"
    out.mkdir(parents=True, exist_ok=True)

    with ProcessPoolExecutor(args.workers) as pool:
        results, tracking = zip(*pool.map(partial(run_scene, stage=args.stage), seeds))

    write_tables(results, out, args.stage)
    summary = summarise(results, args.stage)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if args.stage == 1:
        # Show the scene with the largest TCP error, not a flattering one.
        worst = int(np.argmax([t["tcp_err"].max() for t in tracking]))
        plot_tracking(tracking[worst], results[worst].seed, out / "tracking_error.png")
        plot_error_summary(results, out / "tracking_error_summary.png")
    else:
        plot_stage2(results, load_config()["collision"]["d_safe"], out / "overview.png")

    print((out / "results.md").read_text())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
