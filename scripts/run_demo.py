"""Record a video of the task.

    python scripts/run_demo.py --stage 2 --seeds 1000 1001 1002
"""

import argparse
import os
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")  # offscreen rendering without a window

import imageio

from panda_pp import ROOT, load_config
from panda_pp.robot import RobotModel
from panda_pp.scene import build_model, sample_scene
from panda_pp.sim import Simulation, VideoRecorder
from panda_pp.task import PickPlaceTask


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stage", type=int, choices=[1, 2], default=1)
    ap.add_argument("--seeds", type=int, nargs="+", help="default: the first three of the stage")
    ap.add_argument("--out", type=Path, help="default: results/stage<N>/demo.mp4")
    args = ap.parse_args()

    cfg = load_config()
    first = cfg["seeds"][f"stage{args.stage}"]["start"]
    args.seeds = args.seeds or [first, first + 1, first + 2]
    args.out = args.out or ROOT / "results" / f"stage{args.stage}" / "demo.mp4"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(args.out, fps=30, codec="libx264", quality=8,
                            macro_block_size=8) as writer:
        for seed in args.seeds:
            scene = sample_scene(cfg, seed, args.stage)
            model = build_model(scene, cfg)
            robot = RobotModel(model, cfg)
            recorder = VideoRecorder(model, writer, label=f"scene {seed}")
            sim = Simulation(model, robot, cfg, recorder)
            result = PickPlaceTask(sim, robot, scene, cfg, args.stage).run()
            recorder.close()
            print(f"scene {seed}: {'ok' if result.success else 'FAILED, ' + result.reason}, "
                  f"placed {result.metrics['place_error_mm']:.1f} mm from the target")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
