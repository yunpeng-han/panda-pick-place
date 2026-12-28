"""Stage 1 scenes with and without acceleration feedforward.

    python scripts/compare_controllers.py
"""

import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
from run_benchmark import run_scene

from panda_pp import ROOT, load_config
from panda_pp.plots import plot_controller_comparison

NO_FF = ["control.feedforward=false", "control.damping_compensation=false"]
CONTROLLERS = {
    "before: no feedforward,\nkp 2000": NO_FF + [
        "control.kp=[2000, 2000, 2000, 2000, 1000, 800, 400]",
        "control.kd=[80, 110, 95, 90, 25, 22, 13]"],
    "new gains, but\nno feedforward": NO_FF,
    "now: feedforward,\nkp 1700": [],
}


def main():
    s = load_config()["seeds"]["stage1"]
    seeds = range(s["start"], s["start"] + s["count"])
    out = ROOT / "results" / "control"
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(min(12, os.cpu_count())) as pool:
        groups = {name: [r for r, _ in pool.map(partial(run_scene, overrides=o), seeds)]
                  for name, o in CONTROLLERS.items()}

    rows = [("successes", lambda r: r.success, sum, "{:d}"),
            ("arm deviation, free motion, max [mm]", lambda r: r.metrics["max_arm_deviation_free_mm"], max, "{:.2f}"),
            ("arm deviation, free motion, mean [mm]", lambda r: r.metrics["max_arm_deviation_free_mm"], np.mean, "{:.2f}"),
            ("TCP error, free motion, max [mm]", lambda r: r.metrics["max_tcp_error_free_mm"], max, "{:.2f}"),
            ("TCP error, straight lines, max [mm]", lambda r: r.metrics["max_tcp_error_line_mm"], max, "{:.2f}"),
            ("place error, max [mm]", lambda r: r.metrics["place_error_mm"], max, "{:.2f}"),
            ("torque / limit, max", lambda r: r.metrics["max_torque_ratio"], max, "{:.2f}")]
    rows += [(f"joint {j + 1} error, max [mrad]",
              lambda r, j=j: r.metrics["max_joint_error_mrad"][j], max, "{:.2f}") for j in range(7)]
    text = "| 20 scenes, seeds 0-19 | " + " | ".join(n.replace("\n", " ") for n in groups) + " |\n"
    text += "|" + "---|" * (len(groups) + 1) + "\n"
    for name, get, reduce, fmt in rows:
        text += f"| {name} | " + " | ".join(
            fmt.format(reduce([get(r) for r in rs])) for rs in groups.values()) + " |\n"
    (out / "stage1_comparison.md").write_text(text)
    plot_controller_comparison(groups, out / "stage1_comparison.png")
    print(text)


if __name__ == "__main__":
    main()
