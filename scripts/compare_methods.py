"""Stage 3: compare the planning methods A, A+ and B on the same scenes.

    python scripts/compare_methods.py --seeds stage3_dev
    python scripts/compare_methods.py --seeds stage3

A, A+ and B are explained in src/panda_pp/planning/free_motion.py. In every scene they get the
same grasp, the same IK solutions and the same initial path. Methods are compared scene by
scene. The analysis was fixed before the scenes of stage3 were run (CLAUDE.md, stage 3): the
main result is the paired difference in motion time between A+ and B.

Planning times are only valid with --workers 1, the default, on an otherwise idle computer.
"""

import argparse
import json
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")  # one core per process, for fair timing

import numpy as np
from run_benchmark import run_scene, write_csv

from panda_pp import ROOT, load_config
from panda_pp.planning.free_motion import METHODS
from panda_pp.plots import plot_methods

PAIRS = [("A", "A+"), ("A+", "B"), ("A", "B")]
# (metric, name, digits); lower is better for all of them. The first four add up the two large
# motions that the methods plan, to the object and to the target.
MOTION = ("compared_duration", "compared_smoothness", "compared_length")
COMPARED = [
    ("compared_duration", "motion time [s]", 3),
    ("compared_smoothness", "sum of acceleration changes [rad/s²]", 1),
    ("compared_length", "path length [rad]", 3),
    ("compared_planning_time", "planning time [s]", 3),
    ("place_error_mm", "place error [mm]", 3),
]
SAME = 1e-3    # relative differences below this count as equal
MIN_GROUP = 10  # no confidence interval for smaller groups

NOTES = """\
- A: trapezoidal timing. A+: the same path, time-optimal. B: trajectory optimisation, falls back to A+.
- Motion time, acceleration changes, path length and planning time cover the motions to the object and to the target.
- Main result: motion time, A+ → B. Everything else is secondary.
- The objective of B contains a penalty on accelerations and their changes. That B does well on this metric is by design and no independent evidence.
- Distance to obstacles: the path search keeps 22 mm, the optimisation of B 25 mm (sphere model). All finished trajectories are checked with 20 mm against the real meshes. This puts B at a slight disadvantage.
- A scene in which B falls back for at least one motion counts as 0 in the paired differences A+ → B of motion time, acceleration changes and path length. It is not removed. Planning time and place error are always the measured ones.
- The first obstacle of every scene stands between object and target, so the direct path of the motion to the target is normally blocked. The group with 0 blocked motions can therefore be empty.
"""


def run_all_methods(seed):
    """The order changes from scene to scene: whichever method runs first finds cold caches,
    which would otherwise always count against the same one."""
    first = seed % len(METHODS)
    results = {m: run_scene(seed, stage=3, method=m)[0] for m in METHODS[first:] + METHODS[:first]}
    return {m: results[m] for m in METHODS}


def quartiles(values, digits, sign=True):
    q1, q2, q3 = np.percentile(values, [25, 50, 75])
    f = f"{{:{'+' if sign else ''}.{digits}f}}"
    return f"{f.format(q2)} [{f.format(q1)}, {f.format(q3)}]"


def median_interval(values, samples=10000, seed=0):
    """95 % confidence interval of the median: percentile bootstrap over scenes."""
    values = np.asarray(values)
    picks = np.random.default_rng(seed).integers(0, len(values), (samples, len(values)))
    return np.percentile(np.median(values[picks], axis=1), [2.5, 97.5])


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(map(str, r)) + " |" for r in rows]) + "\n"


def overall(runs):
    """Results of every method on its own. B includes its fallback to A+."""
    feasible = [s for s in runs if any(r.metrics["grasp"] for r in s.values())]
    rows = {}

    def add(name, get):
        rows[name] = [get([s[m] for s in runs], [s[m] for s in feasible]) for m in METHODS]

    def values(rs, key):
        return [r.metrics[key] for r in rs if key in r.metrics and r.metrics["grasp"]]

    def share(rs, ok=lambda r: r.success):
        return f"{sum(map(ok, rs))}/{len(rs)}"

    add("success, all scenes", lambda a, f: share(a))
    add("success, scenes with a feasible grasp", lambda a, f: share(f))
    add("success at the first attempt", lambda a, f: share(a, lambda r: r.success and not r.attempts))
    add("runs with unexpected contact", lambda a, f: share(a, lambda r: "unexpected contact" in r.reason))
    for key, name, digits in COMPARED:
        add(f"{name}, median [quartiles]", lambda a, f: quartiles(values(f, key), digits, False))
    t = "compared_planning_time"
    add("planning time [s], mean / 95 %", lambda a, f:
        f"{np.mean(values(f, t)):.2f} / {np.percentile(values(f, t), 95):.2f}")
    add("place error [mm], max", lambda a, f: f"{max(values(f, 'place_error_mm')):.2f}")
    add("arm deviation in large motions [mm], max", lambda a, f:
        f"{max(values(f, 'max_arm_deviation_free_mm')):.2f}")
    add("torque / limit, max", lambda a, f: f"{max(values(f, 'max_torque_ratio')):.2f}")
    add("distance to obstacles in large motions [mm], min", lambda a, f:
        f"{min(values(f, 'min_clearance_mm')):.1f}")
    return rows


def all_succeeded(runs):
    return [s for s in runs if all(r.success for r in s.values())]


def change(scenes, key, old, new):
    """Absolute and relative (in %) change of a metric in every scene. From A+ to B, scenes with
    a fallback count as no change (see NOTES)."""
    x, y = (np.array([s[m].metrics[key] for s in scenes]) for m in (old, new))
    if (old, new) == ("A+", "B") and key in MOTION:
        y = np.where([bool(s["B"].metrics["fallbacks"]) for s in scenes], x, y)
    return y - x, 100 * (y - x) / x


def main_result(runs):
    """Motion time of B against A+, for all scenes and by the number of motions (of two) whose
    direct path is blocked. That number is the same for all methods."""
    common = all_succeeded(runs)
    groups = {"all": common}
    for n in range(3):
        groups[f"{n} blocked"] = [s for s in common if s["A+"].metrics["compared_blocked"] == n]
    out = {}
    for name, scenes in groups.items():
        out[name] = row = {"scenes": len(scenes)}
        if not scenes:
            continue
        for unit, values, digits in zip(("s", "%"), change(scenes, "compared_duration", "A+", "B"), (3, 1)):
            row[f"difference [{unit}]"] = quartiles(values, digits)
            if len(scenes) >= MIN_GROUP:
                low, high = median_interval(values)
                row[f"95 % CI [{unit}]"] = f"{low:+.{digits}f} to {high:+.{digits}f}"
        faster = change(scenes, "compared_duration", "A+", "B")[1]
        row["faster / slower"] = f"{(faster < -100 * SAME).sum()} / {(faster > 100 * SAME).sum()}"
        for key, label in (("compared_smoothness", "acceleration changes [%]"),
                           ("compared_length", "path length [%]")):
            row[label] = quartiles(change(scenes, key, "A+", "B")[1], 1)
        row["planning time [s]"] = quartiles(change(scenes, "compared_planning_time", "A+", "B")[0], 2)
    return out


def paired(runs):
    """Differences within a scene, over the scenes in which all methods succeeded."""
    common = all_succeeded(runs)
    out = {}
    for key, name, digits in COMPARED:
        for old, new in PAIRS:
            difference, percent = change(common, key, old, new)
            seeds = [s[old].seed for s in common]
            out[f"{name}, {old} → {new}"] = {
                "difference": quartiles(difference, digits),
                "percent": quartiles(percent, 1),
                "better": int((percent < -100 * SAME).sum()),
                "worse": int((percent > 100 * SAME).sum()),
                "worse_scenes": {s: round(float(p), 1) for s, p in zip(seeds, percent)
                                 if p > 100 * SAME},
            }
    return len(common), out


def optimiser_alone(runs):
    """How often B needs no fallback. The two large motions of a scene are two problems."""
    planned = [s["B"] for s in runs if "optimised" in s["B"].metrics]
    reasons = {r.seed: r.metrics["fallbacks"] for r in planned if r.metrics["fallbacks"]}
    kinds = Counter(part.split(": ", 1)[1] for text in reasons.values() for part in text.split("; "))
    executed = {s["B"].seed: s["B"].metrics["compared_duration"] - s["A+"].metrics["compared_duration"]
                for s in runs if s["B"].seed in reasons}
    return {"motions": 2 * len(planned), "motions_solved": sum(r.metrics["optimised"] for r in planned),
            "scenes": len(planned), "scenes_without_fallback": len(planned) - len(reasons),
            "success_without_fallback": sum(r.success and not r.metrics["fallbacks"] for r in planned),
            "motions_with_fallback": sum(kinds.values()), "reasons": dict(kinds), "fallbacks": reasons,
            "executed_difference_s": {s: round(d, 3) for s, d in executed.items()}}


def report(runs, seeds_name, workers=1):
    n, pairs = paired(runs)
    result = main_result(runs)
    columns = list(result["all"])
    differs = [s["A"].seed for s in all_succeeded(runs)
               if len({(r.metrics["compared_blocked"], r.metrics["grasp"]) for r in s.values()}) > 1]
    alone = optimiser_alone(runs)
    failures = {m: {s[m].seed: f"{s[m].failed_in}: {s[m].reason}" for s in runs if not s[m].success}
                for m in METHODS}
    retried = {m: [s[m].seed for s in runs if s[m].success and s[m].attempts] for m in METHODS}
    by_reason = {}  # (scene, reason) -> methods
    for m in METHODS:
        for item in failures[m].items():
            by_reason.setdefault(item, []).append(m)
    first = [s["A"].seed for s in runs]
    text = [f"# A, A+ and B on {len(runs)} scenes (`{seeds_name}`, seeds {first[0]} to {first[-1]})\n",
            NOTES + f"- Planning times were measured with {workers} process(es)"
            + (".\n" if workers == 1 else " in parallel and are too long.\n"),
            f"## Main result: B against A+, {n} scenes in which all methods succeeded\n",
            "Difference within a scene, B minus A+: median [quartiles] and the bootstrap confidence "
            "interval of the median. Negative is better. Groups: number of the two motions whose "
            f"direct path is blocked. No interval for groups below {MIN_GROUP} scenes.\n",
            table(["", *result], [[c, *(g.get(c, "-") for g in result.values())] for c in columns]),
            "Scenes in which the methods ended up with different grasps or groups: "
            f"{', '.join(map(str, differs)) or 'none'}.\n",
            "## Every method on its own\n",
            table(["", *METHODS], [[k, *v] for k, v in overall(runs).items()]),
            f"## All paired differences, {n} scenes\n",
            "Median [quartiles] of the difference within a scene. Negative is better.\n",
            table(["", "difference", "in %", "better", "worse"],
                  [[k, v["difference"], v["percent"], v["better"], v["worse"]] for k, v in pairs.items()]),
            "## B without its fallback\n",
            f"{alone['motions_solved']} of {alone['motions']} motions solved and valid, "
            f"{alone['motions_with_fallback']} fell back to A+. "
            f"{alone['scenes_without_fallback']} of {alone['scenes']} scenes without fallback, "
            f"{alone['success_without_fallback']} of them successful.\n",
            *([table(
                ["scene", "motion and reason", "motion time as executed, B minus A+ [s]"],
                [[s, why, f"{alone['executed_difference_s'][s]:+.3f}"]
                 for s, why in alone["fallbacks"].items()])] if alone["fallbacks"] else []),
            "## Scenes in which B is worse\n",
            table(["", "scenes (change in %)"],
                  [[f"{name}, than {old}",
                    ", ".join(f"{s} ({c:+.1f})" for s, c in
                              pairs[f"{name}, {old} → B"]["worse_scenes"].items()) or "none"]
                   for _, name, _ in COMPARED[:3] + COMPARED[4:] for old in ("A", "A+")]),
            "## Failures\n",
            table(["scene", "methods", "reason"],
                  [[s, ", ".join(ms), why] for (s, why), ms in sorted(by_reason.items())] or [["-"] * 3]),
            "Successful after a retry: " + ("; ".join(
                f"{m}: {', '.join(map(str, seeds))}" for m, seeds in retried.items() if seeds) or "none")
            + ".\n"]
    summary = {"seeds": first, "main_result": result, "different_grasp": differs,
               "overall": overall(runs), "paired_scenes": n, "paired": pairs, "B_alone": alone,
               "failures": failures, "retried": retried}
    return "\n".join(text), summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--seeds", choices=["stage3_dev", "stage3_dev2", "stage3"], default="stage3_dev",
                    help="set of scenes from configs/default.yaml")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", type=Path, help="default: results/stage3/<seeds>")
    args = ap.parse_args()

    s = load_config()["seeds"][args.seeds]
    out = args.out or ROOT / "results" / "stage3" / args.seeds
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        runs = list(pool.map(run_all_methods, range(s["start"], s["start"] + s["count"])))

    flat = [(m, r[m]) for r in runs for m in METHODS]
    write_csv([r for _, r in flat], out / "results.csv", labels=[m for m, _ in flat])
    text, summary = report(runs, args.seeds, args.workers)
    summary["workers"] = args.workers
    (out / "comparison.md").write_text(text)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
    plot_methods(runs, out / "comparison.png")
    print(text)


if __name__ == "__main__":
    main()
