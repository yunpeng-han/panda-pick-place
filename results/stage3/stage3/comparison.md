# A, A+ and B on 100 scenes (`stage3`, seeds 2000 to 2099)

- A: trapezoidal timing. A+: the same path, time-optimal. B: trajectory optimisation, falls back to A+.
- Motion time, acceleration changes, path length and planning time cover the motions to the object and to the target.
- Main result: motion time, A+ → B. Everything else is secondary.
- The objective of B contains a penalty on accelerations and their changes. That B does well on this metric is by design and no independent evidence.
- Distance to obstacles: the path search keeps 22 mm, the optimisation of B 25 mm (sphere model). All finished trajectories are checked with 20 mm against the real meshes. This puts B at a slight disadvantage.
- A scene in which B falls back for at least one motion counts as 0 in the paired differences A+ → B of motion time, acceleration changes and path length. It is not removed. Planning time and place error are always the measured ones.
- The first obstacle of every scene stands between object and target, so the direct path of the motion to the target is normally blocked. The group with 0 blocked motions can therefore be empty.
- Planning times were measured with 1 process(es).

## Main result: B against A+, 94 scenes in which all methods succeeded

Difference within a scene, B minus A+: median [quartiles] and the bootstrap confidence interval of the median. Negative is better. Groups: number of the two motions whose direct path is blocked. No interval for groups below 10 scenes.

|  | all | 0 blocked | 1 blocked | 2 blocked |
|---|---|---|---|---|
| scenes | 94 | 3 | 76 | 15 |
| difference [s] | -0.109 [-0.426, +0.000] | +0.018 [-0.015, +0.030] | -0.107 [-0.356, +0.008] | -0.153 [-0.682, -0.085] |
| 95 % CI [s] | -0.221 to -0.050 | - | -0.232 to -0.037 | -0.706 to -0.067 |
| difference [%] | -3.7 [-12.7, +0.0] | +0.4 [-1.1, +0.8] | -4.1 [-11.8, +0.2] | -3.8 [-19.4, -1.9] |
| 95 % CI [%] | -7.6 to -1.3 | - | -8.3 to -1.0 | -17.9 to -1.3 |
| faster / slower | 69 / 23 | 1 / 2 | 55 / 20 | 13 / 1 |
| acceleration changes [%] | -29.9 [-44.7, -15.3] | +7.3 [+3.6, +22.0] | -29.3 [-40.0, -15.0] | -50.0 [-55.2, -32.0] |
| path length [%] | +0.1 [-4.7, +2.0] | +1.8 [+1.6, +2.1] | +0.1 [-3.9, +1.9] | -2.2 [-10.8, +2.9] |
| planning time [s] | +0.34 [+0.28, +0.49] | +0.29 [+0.24, +0.35] | +0.32 [+0.27, +0.47] | +0.52 [+0.36, +0.84] |

Scenes in which the methods ended up with different grasps or groups: none.

## Every method on its own

|  | A | A+ | B |
|---|---|---|---|
| success, all scenes | 94/100 | 94/100 | 94/100 |
| success, scenes with a feasible grasp | 94/94 | 94/94 | 94/94 |
| success at the first attempt | 94/100 | 94/100 | 94/100 |
| runs with unexpected contact | 0/100 | 0/100 | 0/100 |
| motion time [s], median [quartiles] | 4.740 [3.850, 5.611] | 3.454 [2.866, 4.087] | 3.204 [2.563, 3.847] |
| sum of acceleration changes [rad/s²], median [quartiles] | 48.8 [41.9, 55.8] | 94.3 [73.2, 113.8] | 60.1 [53.0, 72.4] |
| path length [rad], median [quartiles] | 3.635 [3.020, 4.223] | 3.635 [3.020, 4.223] | 3.490 [2.944, 4.031] |
| planning time [s], median [quartiles] | 0.136 [0.094, 0.171] | 0.126 [0.081, 0.160] | 0.474 [0.398, 0.600] |
| place error [mm], median [quartiles] | 0.342 [0.240, 0.436] | 0.419 [0.319, 0.506] | 0.475 [0.310, 0.606] |
| planning time [s], mean / 95 % | 0.13 / 0.20 | 0.12 / 0.19 | 0.57 / 1.18 |
| place error [mm], max | 0.84 | 0.90 | 1.20 |
| arm deviation in large motions [mm], max | 0.99 | 1.01 | 1.45 |
| torque / limit, max | 0.65 | 0.65 | 0.65 |
| distance to obstacles in large motions [mm], min | 20.1 | 20.1 | 20.1 |

## All paired differences, 94 scenes

Median [quartiles] of the difference within a scene. Negative is better.

|  | difference | in % | better | worse |
|---|---|---|---|---|
| motion time [s], A → A+ | -1.061 [-1.932, -0.370] | -25.7 [-37.6, -9.6] | 90 | 0 |
| motion time [s], A+ → B | -0.109 [-0.426, +0.000] | -3.7 [-12.7, +0.0] | 69 | 23 |
| motion time [s], A → B | -1.322 [-2.469, -0.399] | -31.9 [-43.6, -11.6] | 90 | 4 |
| sum of acceleration changes [rad/s²], A → A+ | +47.1 [+28.2, +66.6] | +99.3 [+59.0, +139.2] | 0 | 90 |
| sum of acceleration changes [rad/s²], A+ → B | -30.6 [-47.4, -10.4] | -29.9 [-44.7, -15.3] | 85 | 7 |
| sum of acceleration changes [rad/s²], A → B | +16.4 [+5.9, +22.0] | +33.8 [+12.3, +50.6] | 11 | 82 |
| path length [rad], A → A+ | -0.000 [-0.000, -0.000] | -0.0 [-0.0, -0.0] | 0 | 0 |
| path length [rad], A+ → B | +0.004 [-0.137, +0.091] | +0.1 [-4.7, +2.0] | 43 | 47 |
| path length [rad], A → B | +0.014 [-0.137, +0.091] | +0.5 [-4.7, +2.0] | 43 | 49 |
| planning time [s], A → A+ | -0.008 [-0.017, +0.000] | -6.5 [-12.8, -0.0] | 70 | 23 |
| planning time [s], A+ → B | +0.338 [+0.275, +0.493] | +325.1 [+213.8, +497.6] | 0 | 94 |
| planning time [s], A → B | +0.317 [+0.265, +0.483] | +286.4 [+198.7, +428.8] | 0 | 94 |
| place error [mm], A → A+ | +0.028 [-0.000, +0.103] | +8.1 [-0.1, +28.0] | 24 | 66 |
| place error [mm], A+ → B | +0.039 [-0.016, +0.148] | +8.9 [-5.4, +38.6] | 27 | 65 |
| place error [mm], A → B | +0.072 [-0.009, +0.268] | +25.6 [-2.2, +86.5] | 27 | 67 |

## B without its fallback

186 of 188 motions solved and valid, 2 fell back to A+. 92 of 94 scenes without fallback, 92 of them successful.

| scene | motion and reason | motion time as executed, B minus A+ [s] |
|---|---|---|
| 2000 | TRANSPORT: too close (object-obstacle0) | +0.016 |
| 2021 | TRANSPORT: too close (object-obstacle2) | +0.021 |

## Scenes in which B is worse

|  | scenes (change in %) |
|---|---|
| motion time [s], than A | 2002 (+0.2), 2016 (+0.4), 2024 (+1.1), 2092 (+1.0) |
| motion time [s], than A+ | 2002 (+1.0), 2004 (+0.5), 2005 (+0.9), 2012 (+1.0), 2013 (+0.5), 2015 (+0.3), 2016 (+0.4), 2018 (+1.2), 2024 (+1.1), 2027 (+0.8), 2029 (+1.0), 2042 (+0.4), 2046 (+1.0), 2051 (+1.1), 2052 (+0.9), 2063 (+0.4), 2067 (+0.8), 2070 (+1.5), 2085 (+1.0), 2087 (+1.1), 2090 (+0.9), 2092 (+1.3), 2098 (+0.2) |
| sum of acceleration changes [rad/s²], than A | 2000 (+107.5), 2003 (+9.5), 2004 (+23.3), 2005 (+4.3), 2006 (+45.7), 2007 (+50.3), 2008 (+34.6), 2009 (+47.8), 2010 (+40.6), 2011 (+10.2), 2012 (+9.4), 2013 (+12.5), 2014 (+43.9), 2015 (+23.8), 2016 (+7.3), 2017 (+50.7), 2018 (+30.6), 2019 (+59.2), 2020 (+41.1), 2021 (+61.2), 2022 (+36.7), 2023 (+51.1), 2025 (+28.5), 2026 (+2.7), 2027 (+4.9), 2028 (+45.5), 2029 (+31.9), 2030 (+46.4), 2032 (+57.5), 2033 (+30.6), 2035 (+59.4), 2037 (+57.3), 2038 (+26.4), 2039 (+46.6), 2040 (+51.8), 2041 (+70.6), 2043 (+6.6), 2044 (+26.4), 2045 (+36.4), 2046 (+2.3), 2047 (+44.0), 2048 (+39.8), 2050 (+71.5), 2051 (+37.1), 2052 (+1.6), 2054 (+52.8), 2055 (+44.3), 2056 (+65.9), 2058 (+24.5), 2059 (+37.6), 2060 (+33.0), 2062 (+41.5), 2063 (+13.6), 2064 (+74.8), 2065 (+20.8), 2066 (+12.3), 2068 (+38.7), 2069 (+52.7), 2072 (+15.3), 2074 (+25.8), 2075 (+31.6), 2076 (+93.3), 2077 (+41.3), 2078 (+38.0), 2079 (+59.5), 2081 (+38.4), 2082 (+61.9), 2083 (+40.0), 2084 (+59.4), 2085 (+12.4), 2086 (+65.3), 2087 (+31.2), 2088 (+60.9), 2089 (+65.2), 2091 (+60.1), 2092 (+16.5), 2094 (+21.8), 2095 (+17.7), 2096 (+63.3), 2097 (+15.8), 2098 (+5.3), 2099 (+25.3) |
| sum of acceleration changes [rad/s²], than A+ | 2008 (+19.8), 2016 (+7.3), 2022 (+36.7), 2028 (+8.5), 2040 (+0.9), 2074 (+16.5), 2092 (+15.7) |
| path length [rad], than A | 2000 (+0.7), 2002 (+2.3), 2003 (+2.4), 2004 (+0.8), 2005 (+4.6), 2008 (+2.0), 2011 (+1.9), 2012 (+1.9), 2013 (+3.3), 2015 (+0.9), 2016 (+1.8), 2018 (+0.6), 2021 (+0.6), 2022 (+1.4), 2024 (+2.3), 2026 (+3.5), 2027 (+7.8), 2028 (+1.7), 2029 (+1.1), 2030 (+1.7), 2032 (+1.9), 2033 (+1.0), 2036 (+3.7), 2038 (+3.0), 2040 (+0.3), 2042 (+4.5), 2046 (+2.8), 2049 (+2.0), 2051 (+2.1), 2052 (+8.9), 2056 (+2.8), 2060 (+2.8), 2063 (+2.4), 2064 (+1.3), 2067 (+5.4), 2069 (+2.6), 2070 (+1.0), 2074 (+7.5), 2079 (+0.5), 2082 (+1.1), 2085 (+5.6), 2087 (+4.0), 2088 (+0.9), 2090 (+5.0), 2092 (+3.8), 2094 (+4.8), 2097 (+0.9), 2098 (+1.7), 2099 (+0.5) |
| path length [rad], than A+ | 2002 (+2.3), 2003 (+2.4), 2004 (+0.8), 2005 (+4.6), 2008 (+2.0), 2011 (+1.9), 2012 (+1.9), 2013 (+3.3), 2015 (+0.9), 2016 (+1.8), 2018 (+0.6), 2022 (+1.4), 2024 (+2.3), 2026 (+3.5), 2027 (+7.8), 2028 (+1.7), 2029 (+1.1), 2030 (+1.7), 2032 (+1.9), 2033 (+1.0), 2036 (+3.7), 2038 (+3.0), 2040 (+0.3), 2042 (+4.5), 2046 (+2.8), 2049 (+2.0), 2051 (+2.1), 2052 (+8.9), 2056 (+2.8), 2060 (+2.8), 2063 (+2.4), 2064 (+1.3), 2067 (+5.4), 2069 (+2.6), 2070 (+1.0), 2074 (+7.5), 2079 (+0.5), 2082 (+1.1), 2085 (+5.6), 2087 (+4.0), 2088 (+0.9), 2090 (+5.0), 2092 (+3.8), 2094 (+4.8), 2097 (+0.9), 2098 (+1.7), 2099 (+0.5) |
| place error [mm], than A | 2000 (+5.5), 2003 (+26.3), 2004 (+3.2), 2005 (+59.5), 2006 (+43.9), 2007 (+388.8), 2009 (+163.2), 2010 (+26.8), 2011 (+103.0), 2012 (+24.0), 2013 (+53.2), 2015 (+88.2), 2016 (+3.8), 2017 (+710.4), 2019 (+102.5), 2020 (+5.6), 2021 (+14.7), 2022 (+6.6), 2024 (+32.5), 2025 (+27.0), 2027 (+323.0), 2028 (+55.9), 2029 (+12.4), 2030 (+43.7), 2032 (+497.8), 2033 (+69.4), 2035 (+28.0), 2036 (+4.3), 2037 (+153.4), 2038 (+181.8), 2041 (+14.4), 2042 (+168.2), 2043 (+14.2), 2044 (+204.6), 2045 (+243.7), 2046 (+166.6), 2047 (+63.9), 2051 (+81.6), 2052 (+2.0), 2053 (+13.6), 2054 (+39.4), 2056 (+34.3), 2057 (+57.6), 2062 (+442.9), 2063 (+106.4), 2065 (+22.4), 2066 (+373.5), 2070 (+34.3), 2073 (+14.9), 2076 (+176.8), 2077 (+108.1), 2078 (+27.0), 2079 (+272.1), 2080 (+17.3), 2081 (+44.0), 2082 (+24.9), 2083 (+6.7), 2084 (+589.5), 2085 (+60.2), 2086 (+2.2), 2087 (+40.6), 2088 (+242.5), 2089 (+418.3), 2091 (+599.4), 2094 (+0.7), 2096 (+28.7), 2097 (+37.5) |
| place error [mm], than A+ | 2003 (+21.9), 2004 (+7.8), 2005 (+60.4), 2006 (+3.1), 2007 (+55.7), 2009 (+28.5), 2010 (+3.5), 2011 (+22.6), 2012 (+10.3), 2013 (+54.3), 2015 (+8.4), 2016 (+3.8), 2017 (+108.5), 2018 (+0.2), 2019 (+27.5), 2020 (+4.9), 2022 (+6.7), 2024 (+32.5), 2025 (+3.0), 2027 (+323.9), 2028 (+44.7), 2029 (+10.6), 2030 (+29.8), 2032 (+51.1), 2033 (+36.9), 2035 (+6.9), 2036 (+0.5), 2037 (+25.3), 2038 (+159.5), 2041 (+9.1), 2042 (+82.6), 2044 (+408.0), 2045 (+145.8), 2046 (+172.2), 2047 (+8.8), 2051 (+70.9), 2052 (+5.5), 2053 (+8.0), 2054 (+20.1), 2056 (+34.5), 2057 (+61.7), 2062 (+184.2), 2063 (+57.4), 2064 (+1.6), 2065 (+10.5), 2066 (+41.8), 2068 (+18.9), 2070 (+5.9), 2076 (+42.4), 2077 (+61.0), 2078 (+12.2), 2079 (+13.9), 2080 (+17.3), 2081 (+4.0), 2082 (+18.8), 2084 (+104.9), 2085 (+61.2), 2086 (+2.8), 2087 (+39.1), 2088 (+16.4), 2089 (+24.1), 2091 (+31.2), 2096 (+82.4), 2097 (+57.8), 2099 (+14.0) |

## Failures

| scene | methods | reason |
|---|---|---|
| 2001 | A, A+, B | PLAN: no feasible grasp: pre-place descent: collision (6x), pre-place: no collision-free IK (2x) |
| 2031 | A, A+, B | PLAN: no feasible grasp: object too wide (4x), pregrasp: no collision-free IK (4x) |
| 2034 | A, A+, B | PLAN: no feasible grasp: object too wide (4x), pregrasp: no collision-free IK (4x) |
| 2061 | A, A+, B | PLAN: no feasible grasp: object too wide (4x), pre-place: no collision-free IK (4x) |
| 2071 | A, A+, B | PLAN: no feasible grasp: pregrasp: no collision-free IK (4x), pre-place: no collision-free IK (3x), pregrasp descent: collision (1x) |
| 2093 | A, A+, B | PLAN: no feasible grasp: pregrasp: no collision-free IK (8x) |

Successful after a retry: none.
