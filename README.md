# Pick and Place with a Franka Panda: Planning and Control

A Franka Panda arm picks and places objects around obstacles in MuJoCo. Three ways of planning its large motions are compared scene by scene on 100 random scenes.

![A+ and B side by side](results/stage3/demo.gif)

*Left: time-optimal timing (A+). Right: trajectory optimization (B). This scene is hand-picked (seed 2066, 3 obstacles). B is 25% faster here; the median over all scenes is 3.7%. Full video: [demo.mp4](results/stage3/demo.mp4)*

The focus is motion planning: grasp selection, RRT-Connect, time-optimal path parameterization and trajectory optimization. Control uses standard methods, and the poses of all objects and obstacles are read directly from the simulation. RRT-Connect, path shortcutting, TOPP-RA, inverse kinematics and the controller are implemented in this project without a planning library. The trajectory optimization is solved with CasADi and IPOPT.

## Main results

| Stage | Content | Success | Unexpected contacts |
|---|---|---|---|
| 1 | Single cube, no obstacles | 20/20 | 0 |
| 2 | Random boxes, 1–3 obstacles, retries | 45/50 | 0 |
| 3 | As stage 2, 100 new scenes, three methods compared | 94/100 (same for all three methods) | 0 |

All failures in stages 2 and 3 happen during planning, because no feasible grasp exists among the candidates. The arm does not move in these scenes.

| Stage 3 | A: trapezoidal timing | A+: same path, time-optimal | B: trajectory optimization |
|---|---|---|---|
| Motion time, median [s] | 4.74 | 3.45 | 3.20 |
| Change from the previous method within a scene, median | – | −25.7% | **−3.7%** (95% confidence interval −7.6% to −1.3%) |
| Planning time, mean [s] | 0.13 | 0.12 | 0.57 |

Most of the gain comes from better timing. Trajectory optimization adds a small further gain. Details are in [Stage 3 results](#stage-3-results-what-does-trajectory-optimization-add).

## Installation and usage

Requires Linux and Python 3.12 or later. Offscreen rendering uses EGL. Run all commands from the project root.

```bash
# Install
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .

# Tests and demos
.venv/bin/python -m pytest                                   # about half a minute
.venv/bin/python scripts/run_demo.py --stage 2               # writes results/stage2/demo.mp4
.venv/bin/python scripts/compare_video.py --seed 2066        # A+ and B side by side, writes results/stage3/demo.mp4

# Reproduce the experiments
.venv/bin/python scripts/run_benchmark.py --stage 1          # 20 scenes, writes results/stage1/
.venv/bin/python scripts/run_benchmark.py --stage 2          # 50 scenes, writes results/stage2/
.venv/bin/python scripts/compare_methods.py --seeds stage3   # 100 scenes x 3 methods, about 9 minutes
.venv/bin/python scripts/compare_controllers.py              # with and without feedforward, writes results/control/
.venv/bin/python scripts/run_stress_test.py                  # controller stress test, writes results/control/
```

All parameters are in `configs/default.yaml`, including the scene seeds, which were fixed in advance. Tuning used only the development seeds 900–999. Apart from planning times, the results do not depend on machine load or on the number of processes.

## Planning

**Grasp selection.** Objects are grasped from above. There are 8 candidates: 4 angles aligned with the sides of the object × 2 heights. A candidate is feasible only if inverse kinematics (IK) and all straight-line segments work at both the pick and the place. Feasible candidates are scored by joint travel and by distance from the joint limits. IK uses damped least squares with several random initial guesses.

**Large motions.** These steps run in order:

1. **RRT-Connect** searches the 7-dimensional joint space. A held object is included in collision checking and moves with the hand.
2. **Shortcutting** picks two random points on the path and connects them directly if possible.
3. **Corner rounding** uses parabolic blends. If a blend collides, its radius is halved, up to 5 times. Only if that fails does the arm stop at the corner.
4. **Time parameterization** uses the backward and forward passes of TOPP-RA to find the shortest time for this path within the velocity and acceleration limits.
5. **Final check:** the finished trajectory is sampled in time and checked against the safety distance again.

**Trajectory optimization (method B).** Starting from the trajectory of step 4, CasADi and IPOPT adjust path and timing together. This is used only for the motion to the object and the motion to the target:

- The variables are position, velocity and acceleration at 40 points in time, plus the total time. Acceleration is linear between these points, so the discrete kinematics are exact and the velocity and acceleration limits also hold between the points.
- The objective is total time + acceleration penalty + penalty on acceleration changes.
- Spheres cover the arm, the gripper and the held object (251 spheres for arm and gripper). Constraints keep every sphere away from the obstacles and the table. Compared with the real meshes, the distance error of the sphere model is −7.8 to +3.1 mm with a median of −2.6 mm; negative values are conservative.
- The finished trajectory must also pass checks against the real meshes, the joint limits and the torque limits. If the solver does not converge or a check fails, A+ is used instead.

**Straight-line segments.** Approach, lift, lower and retreat solve IK every 5 mm and check for joint jumps.

**Safety distance.** Large motions stay 2 cm away from obstacles and the table. This is more than the largest position deviation in the stress test, 9.6 mm. On straight-line segments, only contact between fingers and object and between object and table is allowed.

**Retries.** If planning fails, the gripper closes on nothing or the object is dropped, the object pose is read again and the next candidate is tried, at most 3 times.

## Control

```text
τ = M(q)·qdd_d + D·qd_d + Kp (q_d − q) + Kd (qd_d − qd) + qfrc_bias
```

The first two terms are feedforward: the torque needed for the planned acceleration, and the passive joint damping. `qfrc_bias` contains gravity and Coriolis forces. Without feedforward, only a position error can produce the torque for accelerating, and that error is roughly `M·qdd/Kp`.

Comparison on the 20 scenes of stage 1 (maximum values):

| | Before: no feedforward, Kp 2000 | After: feedforward, Kp 1700 |
|---|---|---|
| Whole-arm position deviation, large motions [mm] | 6.80 | 0.52 |
| TCP (tool center point) error, large motions [mm] | 6.11 | 0.44 |
| TCP error, straight lines [mm] | 1.05 | 0.50 |

In the stress test, the trajectories really use the full 50% acceleration limit, and `M` and `qfrc_bias` in the controller are deliberately multiplied by 0.9 and 1.1. Largest whole-arm deviation in 1920 runs:

| [mm] | × 0.9 | × 1.0 | × 1.1 |
|---|---|---|---|
| No load | 5.5 | 0.5 | 6.1 |
| Holding a 0.27 kg object (mass unknown to the controller) | 9.6 | 4.3 | 3.5 |

The torque never saturates and reaches at most 91% of the limit. In the same test, the controller without feedforward deviates by up to 37 mm.

With an exact model and no load, Kp 600 is enough to keep the deviation at 0.7 mm. Kp is set to 1700 to handle what feedforward cannot know: model errors and the weight of the object.

The gripper closes with a constant force of 20 N per finger. Whether it holds the object is judged from the finger width after it settles.

## Stage 2 results

50 fixed scenes (seeds 1000–1049), 45 successes, all at the first attempt.

| 45 successful scenes | Mean | Worst |
|---|---|---|
| Placement error [mm] | 0.46 | 1.05 |
| Smallest measured distance to obstacles in large motions [mm] | 21.7 | 20.8 |
| Whole-arm position deviation [mm] | 0.64 | 1.54 |

- In all 45 scenes, at least one direct path is blocked and the arm has to go around.
- Of 186 corners in total, only 2 require a stop.
- Planning takes 0.9 s on average: 0.8 s for grasp selection and 0.15 s for the three large motions (measured with 12 parallel processes, for reference only).

**All 5 failures** occur in planning, because there is no feasible grasp. The arm does not move:

| Seed | Reason |
|---|---|
| 1014, 1024 | The long side of the object is too wide, which leaves 2 angles. At both, the palm is less than 2 cm from an obstacle in the pre-grasp pose |
| 1019 | Long side too wide. At the remaining angles, the forearm or wrist (links 5 and 6) always hits an obstacle about 30 cm high in the grasp pose |
| 1029 | Long side too wide. At the remaining angles, link 5 is less than 2 cm from a 35 cm high obstacle in the pre-grasp pose |
| 1035 | A 36 cm high obstacle stands next to the target, and link 5 hits it at every angle |

Each case was checked again with 250 initial guesses for IK. No collision-free solution was found.

After the first run, the "low" grasp height turned out to be wrong: it pressed the object 0.6 mm into the palm, so 4 of the candidates were almost never valid. The rerun with the corrected height again gave 45/50, with the same failed scenes. The first results are kept in `results/stage2/first_run/`.

## Stage 3 results: what does trajectory optimization add?

100 new scenes (seeds 2000–2099). All three methods use the same grasps, IK solutions and initial paths:

- **A:** the shortened and rounded RRT path with a trapezoidal speed profile. One speed limit and one acceleration limit apply to the whole path.
- **A+:** the same path with time-optimal parameterization.
- **B:** trajectory optimization starting from A+. If it fails, A+ is used.

A → A+ shows the effect of timing alone. A+ → B shows what trajectory optimization adds. The parameters, the seeds and the analysis were committed before the run and not changed afterwards (see stage 3 in `CLAUDE.md`, in Chinese).

### Main result

**The motion time of B is 0.109 s or 3.7% shorter than that of A+** (median of the differences within each scene; 95% bootstrap confidence interval −0.221 to −0.050 s, or −7.6% to −1.3%; quartiles −12.7% and 0.0%).

The gain is reliable, but its median is small and it varies widely between scenes. A quarter of the scenes save more than 12.7%, while B is slower than A+ in 23 scenes, by at most 1.5%. Timing brings the larger gain: the median of A → A+ is −25.7%.

Scenes grouped by how many of the two direct paths are blocked (this depends only on the scene, the grasp and the IK solution, not on the method):

| Motion time, A+ → B | Scenes | Median [quartiles] | 95% confidence interval of the median |
|---|---|---|---|
| All | 94 | −3.7% [−12.7, 0.0] | −7.6% to −1.3% |
| 0 blocked | 3 | +0.4% [−1.1, +0.8] | not given, too few scenes |
| 1 blocked | 76 | −4.1% [−11.8, +0.2] | −8.3% to −1.0% |
| 2 blocked | 15 | −3.8% [−19.4, −1.9] | −17.9% to −1.3% |

Only 3 scenes have no blocked path, because the first obstacle of every scene is placed between object and target and almost always blocks the direct path to the target. On the development seeds, B had a clearly larger advantage when both paths were blocked. The median of the formal scenes does not confirm this.

![Comparison of the three methods](results/stage3/stage3/comparison.png)

### Overall performance of each method

| | A | A+ | B (with fallback) |
|---|---|---|---|
| Success, all scenes | 94/100 | 94/100 | 94/100 |
| Success, scenes with a feasible grasp | 94/94 | 94/94 | 94/94 |
| Unexpected contacts | 0 | 0 | 0 |
| Motion time, median [s] | 4.74 | 3.45 | 3.20 |
| Sum of acceleration changes, median [rad/s²] | 48.8 | 94.3 | 60.1 |
| Path length in joint space, median [rad] | 3.64 | 3.64 | 3.49 |
| Planning time, mean / 95th percentile [s] | 0.13 / 0.20 | 0.12 / 0.19 | 0.57 / 1.18 |
| Placement error, median / max [mm] | 0.34 / 0.84 | 0.42 / 0.90 | 0.48 / 1.20 |
| Largest whole-arm deviation [mm] | 0.99 | 1.01 | 1.45 |
| Largest torque relative to the limit | 65% | 65% | 65% |
| Smallest measured distance to obstacles [mm] | 20.1 | 20.1 | 20.1 |

Motion time, acceleration changes, path length and planning time cover only the motions to the object and to the target. Planning time was measured in a single process and does not include grasp selection.

Secondary metrics, differences within a scene (A+ → B, median [quartiles]):

- **Acceleration changes:** −29.9% [−44.7, −15.3]. The objective of B already contains a smoothness term, so this is not independent evidence. B is still 33.8% higher than A: the smoothest method is also the slowest.
- **Path length:** +0.1% [−4.7, +2.0], practically unchanged.
- **Planning time:** +0.34 s [+0.28, +0.49], more than the motion time saved (median 0.11 s). The optimization pays off only if the same trajectory is executed repeatedly.

The methods do not use exactly the same distance to obstacles: the path search keeps 22 mm and the optimization of B 25 mm, while the finished trajectories of all three methods are checked with 20 mm. This is a slight disadvantage for B.

### B without its fallback

Of 188 motions, 186 were solved and passed all checks. 2 fell back to A+: the motions to the target in scenes 2000 and 2021. In both cases the solver converged, but the check with the real meshes found the held object less than 20 mm from an obstacle. The spheres and the finite number of time points are only approximations. Both scenes count as 0 in the A+ → B differences above and were not removed. The planning time includes failed solves.

[comparison.md](results/stage3/stage3/comparison.md) lists every scene in which B is worse than A or A+.

### The 6 failures

All three methods fail in the same scenes, always in planning, because there is no feasible grasp. The arm does not move:

| Seed | Reason |
|---|---|
| 2031, 2034 | The long side of the object is too wide, which leaves 2 angles. At both, the palm is too close to an obstacle in the pre-grasp pose |
| 2071 | Each pair of angles fails on one side: the palm is too close to an obstacle in the pre-place pose for one pair and in the pre-grasp pose for the other |
| 2061 | Long side too wide. At the remaining angles, links 5 and 6 are too close to a 36 cm high obstacle in the pre-place pose |
| 2093 | A 38 cm high obstacle stands next to the object. At every angle, links 5 and 6 are too close to it in the pre-grasp and grasp poses |
| 2001 | A 36 cm high obstacle stands next to the target. 3 angles reach the pre-place pose, but lowering the object in a straight line always collides. At the fourth angle, link 5 is too close |

Each case was checked again with 250 initial guesses for IK. No feasible solution was found.

### Demo video

[results/stage3/demo.mp4](results/stage3/demo.mp4) shows scene 2066 with A+ on the left and B on the right. **This scene is hand-picked.** It has 3 obstacles, and both direct paths are blocked. B is 25% faster here, far more than the median of 3.7% over all scenes.

## Changes to the simulation model

- The arm actuators are changed to torque control and the gripper actuator to force control. A `tcp` site is added.
- **Finger damping** is raised from 1 to 200 N·s/m. With a constant closing force this limits the speed to about 0.1 m/s, so the fingers do not slam into the object. The grip force at rest is unaffected.
- **The contact time constant of the object** is reduced from 0.02 s to 0.005 s. With the default, the object creeps slowly between the fingers while the arm turns about its base, by up to 3.7 mm per transport. The creep is proportional to this constant and nearly independent of friction, which makes it a numerical error of the contact model.
- **The planner model uses convex meshes with 8 vertices instead of boxes.** MuJoCo's box-box collision is reliable only for touching boxes. For separated boxes closer than `margin`, about 10% of the pairs were not reported in a test, and the distances of the others were overestimated by up to 7 mm. With convex meshes, none of 1500 cases was missed and the error was at most 0.11 mm.

The Panda model in `models/` comes from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) and is licensed under Apache 2.0, see `models/LICENSE`. The changes are listed at the top of `models/panda.xml`. The mesh files are identical to the originals.

## Limitations

- Objects are grasped only from directly above, and the pre-grasp height is fixed at 12 cm. Objects or targets right next to tall obstacles can therefore be infeasible. This explains all 5 failures in stage 2 and all 6 in stage 3. Trajectory optimization does not change the grasp, so it cannot raise the success rate.
- B finds only a local optimum near its initial guess. RRT decides on which side the path passes an obstacle.
- The weights of B favor time but also penalize acceleration. If the initial path is already good, B can be slightly slower than A+ (by at most 1.5%). Other weights would shift the balance between time and smoothness.
- The conclusions apply only to this kind of random scene: 1–3 box-shaped obstacles, with velocity and acceleration limits at 50% of the official values (30% while carrying).
- The gripper never missed or dropped an object in the formal scenes. The retry logic is verified only by tests that inject faults.
- An object that has fallen over is not set upright again; the run counts as failed.
- Collision checking uses convex hulls of the link meshes, which are slightly larger than the real shapes.
- All results are from simulation, without noise in the object poses.

## Note

Claude Code was used as an assistant in the development of this project.
