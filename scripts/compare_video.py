"""Video of two methods side by side in the same scene.

    python scripts/compare_video.py --seed 2066 --note "median over all scenes: 4 % faster"

Both runs are simulated first and then replayed on a common clock that starts with the motion
to the object. The method that finishes first waits for the other one.
"""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # offscreen rendering without a window

import imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from panda_pp import ROOT, load_config
from panda_pp.planning.trajopt import TrajectoryOptimizer
from panda_pp.robot import RobotModel
from panda_pp.scene import build_model, sample_scene
from panda_pp.sim import Simulation
from panda_pp.task import PickPlaceTask

FPS, WIDTH, HEIGHT, HEADER = 30, 960, 720, 120
INK, INK2 = (25, 25, 25), (102, 102, 102)
NAMES = {"A": "A: trapezoidal timing", "A+": "A+: time-optimal timing", "B": "B: trajectory optimisation"}


def simulate(method, seed):
    cfg = load_config()
    scene = sample_scene(cfg, seed, 3)
    model = build_model(scene, cfg)
    robot = RobotModel(model, cfg)
    sim = Simulation(model, robot, cfg)
    result = PickPlaceTask(sim, robot, scene, cfg, 3, method, TrajectoryOptimizer(model, cfg)).run()
    log = {k: np.array(sim.log[k]) for k in ("q", "fingers", "object", "phase")}
    begin = np.argmax(log["phase"] == "PREGRASP")
    return result, {k: v[begin:] for k, v in log.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--methods", nargs=2, default=["A+", "B"], choices=list(NAMES))
    ap.add_argument("--note", default="", help="added to the title, to put the scene in context")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "stage3" / "demo.mp4")
    args = ap.parse_args()

    with ProcessPoolExecutor(2) as pool:
        results, logs = zip(*pool.map(partial(simulate, seed=args.seed), args.methods))
    cfg = load_config()
    scene = sample_scene(cfg, args.seed, 3)
    model = build_model(scene, cfg)
    robot, data = RobotModel(model, cfg), mujoco.MjData(model)
    object_adr = model.joint("object_free").qposadr[0]
    renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
    big, small = ImageFont.load_default(28), ImageFont.load_default(20)
    title = (f"Scene {args.seed}, hand-picked: {len(scene.obstacles)} obstacles, "
             f"{results[0].metrics['compared_blocked']} of 2 direct paths blocked"
             + (f".  {args.note}" if args.note else ""))

    steps = int(round(1 / FPS / model.opt.timestep))
    length = max(len(log["q"]) for log in logs) + int(1.0 / model.opt.timestep)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(args.out, fps=1 / (steps * model.opt.timestep), codec="libx264",
                            quality=8, macro_block_size=8) as writer:
        for step in range(0, length, steps):
            frame = Image.new("RGB", (2 * WIDTH, HEIGHT + HEADER), "white")
            draw = ImageDraw.Draw(frame)
            draw.text((WIDTH, 8), title, font=small, fill=INK2, anchor="ma")
            for i, (method, result, log) in enumerate(zip(args.methods, results, logs)):
                k = min(step, len(log["q"]) - 1)
                data.qpos[robot.qadr], data.qpos[robot.finger_qadr] = log["q"][k], log["fingers"][k]
                data.qpos[object_adr:object_adr + 7] = log["object"][k]
                mujoco.mj_forward(model, data)
                renderer.update_scene(data, camera="demo")
                frame.paste(Image.fromarray(renderer.render()), (i * WIDTH, HEADER))
                x, done = i * WIDTH + 28, step >= len(log["q"])
                draw.text((x, 36), NAMES[method], font=big, fill=INK)
                state = "DONE" if done else log["phase"][k]
                draw.text((x, 78), f"{k * model.opt.timestep:5.2f} s   {state}", font=small, fill=INK)
                draw.text((x + 330, 78), f"two large motions: {result.metrics['compared_duration']:.2f} s",
                          font=small, fill=INK2)
            writer.append_data(np.asarray(frame))
    renderer.close()
    for method, r in zip(args.methods, results):
        print(f"{method}: {'ok' if r.success else 'FAILED, ' + r.reason}, two large motions "
              f"{r.metrics['compared_duration']:.2f} s, whole task {r.metrics['task_time_s']:.2f} s"
              + (f", fallback: {r.metrics['fallbacks']}" if r.metrics.get("fallbacks") else ""))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
