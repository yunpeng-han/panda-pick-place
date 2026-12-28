# A, A+ and B on 50 scenes (`stage3_dev2`, seeds 910 to 959)

- A: trapezoidal timing. A+: the same path, time-optimal. B: trajectory optimisation, falls back to A+.
- Motion time, acceleration changes, path length and planning time cover the motions to the object and to the target.
- Main result: motion time, A+ → B. Everything else is secondary.
- The objective of B contains a penalty on accelerations and their changes. That B does well on this metric is by design and no independent evidence.
- Distance to obstacles: the path search keeps 22 mm, the optimisation of B 25 mm (sphere model). All finished trajectories are checked with 20 mm against the real meshes. This puts B at a slight disadvantage.
- A scene in which B falls back for at least one motion counts as 0 in the paired differences A+ → B of motion time, acceleration changes and path length. It is not removed. Planning time and place error are always the measured ones.
- The first obstacle of every scene stands between object and target, so the direct path of the motion to the target is normally blocked. The group with 0 blocked motions can therefore be empty.
- Planning times were measured with 10 process(es) in parallel and are too long.

## Main result: B against A+, 47 scenes in which all methods succeeded

Difference within a scene, B minus A+: median [quartiles] and the bootstrap confidence interval of the median. Negative is better. Groups: number of the two motions whose direct path is blocked. No interval for groups below 10 scenes.

|  | all | 0 blocked | 1 blocked | 2 blocked |
|---|---|---|---|---|
| scenes | 47 | 0 | 37 | 10 |
| difference [s] | -0.200 [-0.535, -0.022] | - | -0.063 [-0.317, +0.000] | -0.845 [-1.374, -0.535] |
| 95 % CI [s] | -0.364 to -0.049 | - | -0.245 to -0.027 | -1.559 to -0.506 |
| difference [%] | -7.0 [-17.8, -0.5] | - | -2.4 [-11.7, +0.0] | -24.1 [-32.3, -16.9] |
| 95 % CI [%] | -13.7 to -1.8 | - | -8.1 to -0.7 | -33.8 to -16.1 |
| faster / slower | 37 / 9 | - | 27 / 9 | 10 / 0 |
| acceleration changes [%] | -33.7 [-43.5, -18.7] | - | -31.1 [-38.6, -18.1] | -48.7 [-56.7, -44.3] |
| path length [%] | +0.0 [-6.8, +2.9] | - | +1.1 [-1.6, +3.0] | -15.9 [-28.0, -6.3] |
| planning time [s] | +0.45 [+0.31, +0.58] | - | +0.43 [+0.29, +0.52] | +0.59 [+0.44, +1.12] |

Scenes in which the methods ended up with different grasps or groups: none.

## Every method on its own

|  | A | A+ | B |
|---|---|---|---|
| success, all scenes | 47/50 | 47/50 | 47/50 |
| success, scenes with a feasible grasp | 47/47 | 47/47 | 47/47 |
| success at the first attempt | 47/50 | 47/50 | 47/50 |
| runs with unexpected contact | 0/50 | 0/50 | 0/50 |
| motion time [s], median [quartiles] | 4.788 [4.096, 6.091] | 3.417 [2.778, 4.073] | 2.989 [2.413, 3.679] |
| sum of acceleration changes [rad/s²], median [quartiles] | 50.4 [44.2, 58.4] | 99.2 [84.6, 120.4] | 66.1 [54.5, 76.7] |
| path length [rad], median [quartiles] | 3.497 [2.904, 4.341] | 3.497 [2.904, 4.341] | 3.408 [2.747, 4.033] |
| planning time [s], median [quartiles] | 0.156 [0.113, 0.203] | 0.126 [0.099, 0.181] | 0.579 [0.469, 0.710] |
| place error [mm], median [quartiles] | 0.304 [0.231, 0.395] | 0.396 [0.314, 0.544] | 0.436 [0.312, 0.725] |
| planning time [s], mean / 95 % | 0.16 / 0.27 | 0.15 / 0.28 | 0.82 / 2.06 |
| place error [mm], max | 0.65 | 0.86 | 1.14 |
| arm deviation in large motions [mm], max | 1.21 | 1.21 | 1.25 |
| torque / limit, max | 0.63 | 0.63 | 0.64 |
| distance to obstacles in large motions [mm], min | 19.4 | 19.3 | 19.4 |

## All paired differences, 47 scenes

Median [quartiles] of the difference within a scene. Negative is better.

|  | difference | in % | better | worse |
|---|---|---|---|---|
| motion time [s], A → A+ | -1.224 [-2.101, -0.507] | -30.0 [-40.3, -12.6] | 47 | 0 |
| motion time [s], A+ → B | -0.200 [-0.535, -0.022] | -7.0 [-17.8, -0.5] | 37 | 9 |
| motion time [s], A → B | -1.567 [-3.015, -0.615] | -37.4 [-48.5, -15.2] | 47 | 0 |
| sum of acceleration changes [rad/s²], A → A+ | +51.2 [+35.7, +69.8] | +114.6 [+68.6, +143.4] | 0 | 47 |
| sum of acceleration changes [rad/s²], A+ → B | -33.5 [-54.7, -16.6] | -33.7 [-43.5, -18.7] | 45 | 1 |
| sum of acceleration changes [rad/s²], A → B | +15.4 [+8.7, +24.4] | +34.4 [+16.5, +48.6] | 3 | 44 |
| path length [rad], A → A+ | -0.000 [-0.000, -0.000] | -0.0 [-0.0, -0.0] | 0 | 0 |
| path length [rad], A+ → B | +0.000 [-0.284, +0.100] | +0.0 [-6.8, +2.9] | 23 | 23 |
| path length [rad], A → B | +0.015 [-0.284, +0.100] | +0.4 [-6.8, +2.9] | 23 | 24 |
| planning time [s], A → A+ | -0.015 [-0.032, +0.001] | -8.5 [-20.7, +0.5] | 33 | 13 |
| planning time [s], A+ → B | +0.448 [+0.312, +0.576] | +338.2 [+227.1, +517.8] | 0 | 47 |
| planning time [s], A → B | +0.419 [+0.312, +0.562] | +317.6 [+176.9, +473.8] | 0 | 47 |
| place error [mm], A → A+ | +0.064 [+0.004, +0.201] | +21.9 [+1.1, +55.2] | 10 | 37 |
| place error [mm], A+ → B | +0.075 [-0.023, +0.171] | +15.7 [-6.7, +39.2] | 14 | 32 |
| place error [mm], A → B | +0.143 [-0.011, +0.387] | +47.9 [-2.3, +148.7] | 14 | 33 |

## B without its fallback

93 of 94 motions solved and valid, 1 fell back to A+. 46 of 47 scenes without fallback, 46 of them successful.

| scene | motion and reason | motion time as executed, B minus A+ [s] |
|---|---|---|
| 945 | TRANSPORT: too close (object-obstacle1) | -0.058 |

## Scenes in which B is worse

|  | scenes (change in %) |
|---|---|
| motion time [s], than A | none |
| motion time [s], than A+ | 911 (+0.2), 913 (+1.1), 914 (+1.0), 918 (+0.6), 928 (+0.5), 930 (+0.9), 940 (+0.3), 942 (+1.0), 950 (+0.7) |
| sum of acceleration changes [rad/s²], than A | 910 (+17.2), 911 (+17.1), 912 (+17.9), 913 (+41.8), 915 (+21.8), 917 (+18.5), 918 (+8.0), 919 (+68.7), 920 (+10.9), 921 (+15.9), 923 (+62.5), 924 (+57.0), 925 (+28.1), 926 (+42.2), 927 (+44.7), 928 (+12.4), 929 (+50.0), 930 (+2.1), 931 (+97.1), 933 (+37.5), 934 (+47.2), 935 (+62.9), 936 (+41.6), 937 (+64.3), 938 (+53.6), 940 (+1.0), 941 (+44.1), 942 (+1.3), 943 (+41.1), 944 (+21.0), 945 (+173.0), 946 (+50.4), 947 (+32.2), 948 (+75.3), 949 (+31.7), 950 (+3.7), 951 (+24.4), 952 (+81.1), 953 (+45.4), 955 (+31.3), 956 (+11.1), 957 (+39.2), 958 (+46.2), 959 (+34.4) |
| sum of acceleration changes [rad/s²], than A+ | 955 (+18.8) |
| path length [rad], than A | 910 (+6.1), 911 (+1.1), 912 (+2.9), 913 (+3.3), 914 (+4.3), 915 (+3.6), 918 (+1.1), 919 (+1.5), 927 (+3.2), 928 (+1.9), 930 (+3.3), 933 (+1.2), 934 (+2.1), 936 (+3.0), 938 (+1.5), 940 (+5.9), 942 (+4.2), 944 (+3.9), 945 (+0.5), 950 (+5.0), 952 (+2.0), 953 (+0.4), 955 (+2.9), 958 (+0.7) |
| path length [rad], than A+ | 910 (+6.1), 911 (+1.1), 912 (+2.9), 913 (+3.3), 914 (+4.3), 915 (+3.6), 918 (+1.1), 919 (+1.5), 927 (+3.2), 928 (+1.9), 930 (+3.3), 933 (+1.2), 934 (+2.1), 936 (+3.0), 938 (+1.5), 940 (+5.9), 942 (+4.2), 944 (+3.9), 950 (+5.0), 952 (+2.0), 953 (+0.4), 955 (+2.9), 958 (+0.7) |
| place error [mm], than A | 910 (+267.5), 911 (+67.9), 912 (+58.6), 913 (+33.9), 914 (+14.5), 915 (+47.9), 917 (+412.3), 918 (+2.4), 919 (+295.3), 920 (+48.8), 922 (+90.4), 923 (+266.7), 924 (+149.2), 925 (+76.2), 926 (+148.2), 927 (+140.5), 930 (+6.2), 933 (+362.3), 934 (+63.3), 935 (+110.4), 937 (+9.6), 941 (+12.4), 942 (+7.4), 943 (+328.6), 945 (+164.3), 946 (+58.9), 947 (+449.1), 948 (+349.6), 949 (+1067.8), 950 (+42.7), 952 (+308.5), 953 (+18.1), 957 (+122.2) |
| place error [mm], than A+ | 910 (+40.8), 911 (+11.6), 912 (+28.1), 913 (+27.8), 914 (+12.7), 915 (+15.7), 917 (+175.2), 919 (+21.1), 920 (+11.3), 921 (+16.3), 922 (+0.7), 923 (+44.2), 924 (+55.8), 925 (+57.9), 926 (+38.5), 927 (+91.5), 929 (+19.6), 930 (+8.2), 933 (+19.9), 934 (+15.7), 935 (+125.8), 937 (+31.3), 941 (+10.1), 942 (+7.3), 943 (+112.5), 946 (+32.6), 947 (+367.0), 948 (+221.0), 949 (+23.4), 950 (+34.9), 952 (+39.9), 957 (+58.3) |

## Failures

| scene | methods | reason |
|---|---|---|
| 932 | A, A+, B | PLAN: no feasible grasp: object too wide (4x), pregrasp: no collision-free IK (4x) |
| 939 | A, A+, B | PLAN: no feasible grasp: pre-place: no collision-free IK (8x) |
| 954 | A, A+, B | PLAN: no feasible grasp: object too wide (4x), pregrasp descent: collision (4x) |

Successful after a retry: none.
