# A, A+ and B on 10 scenes (`stage3_dev`, seeds 900 to 909)

- A: trapezoidal timing. A+: the same path, time-optimal. B: trajectory optimisation, falls back to A+.
- Motion time, acceleration changes, path length and planning time cover the motions to the object and to the target.
- Main result: motion time, A+ → B. Everything else is secondary.
- The objective of B contains a penalty on accelerations and their changes. That B does well on this metric is by design and no independent evidence.
- Distance to obstacles: the path search keeps 22 mm, the optimisation of B 25 mm (sphere model). All finished trajectories are checked with 20 mm against the real meshes. This puts B at a slight disadvantage.
- A scene in which B falls back for at least one motion counts as 0 in the paired differences A+ → B of motion time, acceleration changes and path length. It is not removed. Planning time and place error are always the measured ones.
- The first obstacle of every scene stands between object and target, so the direct path of the motion to the target is normally blocked. The group with 0 blocked motions can therefore be empty.
- Planning times were measured with 1 process(es).

## Main result: B against A+, 9 scenes in which all methods succeeded

Difference within a scene, B minus A+: median [quartiles] and the bootstrap confidence interval of the median. Negative is better. Groups: number of the two motions whose direct path is blocked. No interval for groups below 10 scenes.

|  | all | 0 blocked | 1 blocked | 2 blocked |
|---|---|---|---|---|
| scenes | 9 | 0 | 7 | 2 |
| difference [s] | -0.074 [-0.111, +0.003] | - | -0.046 [-0.098, +0.006] | -0.144 [-0.179, -0.109] |
| difference [%] | -2.3 [-3.9, +0.1] | - | -1.7 [-3.8, +0.1] | -3.9 [-4.8, -3.1] |
| faster / slower | 6 / 3 | - | 4 / 3 | 2 / 0 |
| acceleration changes [%] | -28.8 [-39.5, -13.7] | - | -23.1 [-30.8, -12.5] | -54.2 [-55.4, -52.9] |
| path length [%] | +1.2 [+0.5, +1.8] | - | +1.2 [+0.7, +2.6] | -1.5 [-3.2, +0.1] |
| planning time [s] | +0.34 [+0.32, +0.53] | - | +0.33 [+0.31, +0.35] | +0.62 [+0.58, +0.67] |

Scenes in which the methods ended up with different grasps or groups: none.

## Every method on its own

|  | A | A+ | B |
|---|---|---|---|
| success, all scenes | 9/10 | 9/10 | 9/10 |
| success, scenes with a feasible grasp | 9/9 | 9/9 | 9/9 |
| success at the first attempt | 9/10 | 9/10 | 9/10 |
| runs with unexpected contact | 0/10 | 0/10 | 0/10 |
| motion time [s], median [quartiles] | 3.151 [2.876, 3.906] | 2.789 [2.637, 3.242] | 2.724 [2.618, 3.168] |
| sum of acceleration changes [rad/s²], median [quartiles] | 53.0 [41.7, 57.5] | 87.0 [71.6, 89.3] | 59.6 [54.7, 61.9] |
| path length [rad], median [quartiles] | 2.822 [2.626, 3.459] | 2.822 [2.626, 3.459] | 2.842 [2.659, 3.502] |
| planning time [s], median [quartiles] | 0.088 [0.080, 0.151] | 0.091 [0.082, 0.147] | 0.439 [0.413, 0.601] |
| place error [mm], median [quartiles] | 0.282 [0.189, 0.540] | 0.363 [0.203, 0.554] | 0.472 [0.343, 0.542] |
| planning time [s], mean / 95 % | 0.13 / 0.24 | 0.12 / 0.22 | 0.53 / 0.79 |
| place error [mm], max | 0.60 | 0.65 | 0.73 |
| arm deviation in large motions [mm], max | 1.38 | 1.38 | 1.29 |
| torque / limit, max | 0.59 | 0.59 | 0.59 |
| distance to obstacles in large motions [mm], min | 21.2 | 21.2 | 21.1 |

## All paired differences, 9 scenes

Median [quartiles] of the difference within a scene. Negative is better.

|  | difference | in % | better | worse |
|---|---|---|---|---|
| motion time [s], A → A+ | -0.664 [-0.859, -0.275] | -17.0 [-26.5, -10.3] | 9 | 0 |
| motion time [s], A+ → B | -0.074 [-0.111, +0.003] | -2.3 [-3.9, +0.1] | 6 | 3 |
| motion time [s], A → B | -0.738 [-0.998, -0.317] | -18.9 [-26.4, -10.2] | 8 | 1 |
| sum of acceleration changes [rad/s²], A → A+ | +36.3 [+26.2, +46.9] | +92.7 [+48.6, +112.5] | 0 | 9 |
| sum of acceleration changes [rad/s²], A+ → B | -23.5 [-35.2, -12.1] | -28.8 [-39.5, -13.7] | 8 | 1 |
| sum of acceleration changes [rad/s²], A → B | +10.9 [+1.0, +24.0] | +29.4 [+1.9, +40.1] | 1 | 8 |
| path length [rad], A → A+ | -0.000 [-0.000, -0.000] | -0.0 [-0.0, -0.0] | 0 | 0 |
| path length [rad], A+ → B | +0.034 [+0.013, +0.080] | +1.2 [+0.5, +1.8] | 2 | 7 |
| path length [rad], A → B | +0.034 [+0.013, +0.080] | +1.2 [+0.5, +1.8] | 2 | 7 |
| planning time [s], A → A+ | -0.002 [-0.008, +0.002] | -2.3 [-5.6, +2.2] | 6 | 3 |
| planning time [s], A+ → B | +0.342 [+0.318, +0.528] | +376.3 [+283.1, +507.7] | 0 | 9 |
| planning time [s], A → B | +0.336 [+0.320, +0.506] | +386.7 [+227.5, +446.7] | 0 | 9 |
| place error [mm], A → A+ | +0.010 [+0.000, +0.031] | +2.6 [+0.0, +8.7] | 1 | 6 |
| place error [mm], A+ → B | +0.076 [+0.027, +0.078] | +12.0 [+6.1, +50.2] | 2 | 7 |
| place error [mm], A → B | +0.061 [+0.025, +0.130] | +21.6 [+8.6, +50.3] | 1 | 8 |

## B without its fallback

18 of 18 motions solved and valid, 0 fell back to A+. 9 of 9 scenes without fallback, 9 of them successful.

## Scenes in which B is worse

|  | scenes (change in %) |
|---|---|
| motion time [s], than A | 907 (+0.8) |
| motion time [s], than A+ | 901 (+0.1), 902 (+0.2), 907 (+1.5) |
| sum of acceleration changes [rad/s²], than A | 900 (+83.4), 901 (+1.9), 902 (+29.4), 903 (+37.4), 904 (+14.3), 905 (+1.6), 906 (+86.2), 908 (+40.1) |
| sum of acceleration changes [rad/s²], than A+ | 908 (+19.3) |
| path length [rad], than A | 900 (+3.9), 902 (+4.8), 903 (+0.9), 904 (+0.5), 906 (+1.8), 907 (+1.3), 908 (+1.2) |
| path length [rad], than A+ | 900 (+3.9), 902 (+4.8), 903 (+0.9), 904 (+0.5), 906 (+1.8), 907 (+1.3), 908 (+1.2) |
| place error [mm], than A | 900 (+183.5), 901 (+0.2), 902 (+96.9), 903 (+21.6), 904 (+13.4), 905 (+21.7), 906 (+8.6), 907 (+50.3) |
| place error [mm], than A+ | 900 (+42.9), 902 (+89.5), 903 (+9.6), 904 (+54.9), 905 (+12.0), 906 (+6.1), 907 (+50.2) |

## Failures

| scene | methods | reason |
|---|---|---|
| 909 | A, A+, B | PLAN: no feasible grasp: object too wide (4x), pre-place: no collision-free IK (4x) |

Successful after a retry: none.
