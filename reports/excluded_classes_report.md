# Excluded Traffic-Sign Classes Report

- **Total Raw Classes:** 71
- **Retained Classes for Main CNN:** 36
- **Excluded Classes:** 35
- **Selection Criteria:** Not in heterogeneous/catch-all list (`Guide_Sign`, `other-sign`), clean total >= 75, train >= 40, val >= 4, test >= 4.

| Class Name | Raw Boxes | Clean Total | Train | Val | Test | Exclusion Reason |
|---|---:|---:|---:|---:|---:|---|
| `Guide_Sign` | 1534 | 0 | 0 | 0 | 0 | Heterogeneous directional highway boards containing variable Arabic/French text rather than a single symbolic sign. |
| `airport` | 17 | 13 | 8 | 3 | 2 | Too few clean samples (13 < 75 minimum threshold). |
| `buses-only` | 33 | 24 | 22 | 0 | 2 | Too few clean samples (24 < 75 minimum threshold). |
| `distance` | 57 | 45 | 28 | 11 | 6 | Too few clean samples (45 < 75 minimum threshold). |
| `domestic-animals` | 31 | 22 | 19 | 1 | 2 | Too few clean samples (22 < 75 minimum threshold). |
| `double-curve-first-left` | 58 | 50 | 41 | 3 | 6 | Too few clean samples (50 < 75 minimum threshold). |
| `end-of-bicycles-only` | 26 | 19 | 13 | 1 | 5 | Too few clean samples (19 < 75 minimum threshold). |
| `end-of-buses-only` | 10 | 10 | 6 | 2 | 2 | Too few clean samples (10 < 75 minimum threshold). |
| `end-of-motorway` | 68 | 62 | 54 | 5 | 3 | Too few clean samples (62 < 75 minimum threshold). |
| `end-of-priority-road` | 54 | 48 | 38 | 5 | 5 | Too few clean samples (48 < 75 minimum threshold). |
| `end-of-prohibition` | 38 | 36 | 30 | 4 | 2 | Too few clean samples (36 < 75 minimum threshold). |
| `falling-rocks-or-debris-right` | 29 | 27 | 25 | 1 | 1 | Too few clean samples (27 < 75 minimum threshold). |
| `gas-station` | 22 | 18 | 16 | 2 | 0 | Too few clean samples (18 < 75 minimum threshold). |
| `give-way-to-oncoming-traffic` | 38 | 28 | 25 | 3 | 0 | Too few clean samples (28 < 75 minimum threshold). |
| `go-straight-or-turn-left` | 61 | 56 | 44 | 5 | 7 | Too few clean samples (56 < 75 minimum threshold). |
| `go-straight-or-turn-right` | 67 | 62 | 50 | 5 | 7 | Too few clean samples (62 < 75 minimum threshold). |
| `hospital` | 52 | 44 | 35 | 5 | 4 | Too few clean samples (44 < 75 minimum threshold). |
| `maximum-speed-limit-10` | 33 | 23 | 16 | 3 | 4 | Too few clean samples (23 < 75 minimum threshold). |
| `maximum-speed-limit-100` | 53 | 49 | 37 | 4 | 8 | Too few clean samples (49 < 75 minimum threshold). |
| `maximum-speed-limit-120` | 51 | 51 | 40 | 4 | 7 | Too few clean samples (51 < 75 minimum threshold). |
| `minimum-safe-distance` | 22 | 20 | 16 | 3 | 1 | Too few clean samples (20 < 75 minimum threshold). |
| `no-bicycles` | 30 | 26 | 23 | 1 | 2 | Too few clean samples (26 < 75 minimum threshold). |
| `no-motor-vehicles` | 24 | 22 | 15 | 2 | 5 | Too few clean samples (22 < 75 minimum threshold). |
| `no-motor-vehicles-except-motorcycles` | 30 | 24 | 20 | 3 | 1 | Too few clean samples (24 < 75 minimum threshold). |
| `no-motorcycles` | 43 | 33 | 25 | 3 | 5 | Too few clean samples (33 < 75 minimum threshold). |
| `no-overtaking-by-heavy-goods-vehicles` | 25 | 22 | 19 | 3 | 0 | Too few clean samples (22 < 75 minimum threshold). |
| `no-pedestrians` | 38 | 25 | 21 | 3 | 1 | Too few clean samples (25 < 75 minimum threshold). |
| `no-vehicles-carrying-dangerous-goods` | 57 | 54 | 40 | 9 | 5 | Too few clean samples (54 < 75 minimum threshold). |
| `one-way-right` | 70 | 60 | 49 | 7 | 4 | Too few clean samples (60 < 75 minimum threshold). |
| `pedestrians-only` | 83 | 73 | 58 | 8 | 7 | Too few clean samples (73 < 75 minimum threshold). |
| `priority-route-at-intersection` | 20 | 20 | 15 | 4 | 1 | Too few clean samples (20 < 75 minimum threshold). |
| `road-narrows` | 63 | 47 | 38 | 3 | 6 | Too few clean samples (47 < 75 minimum threshold). |
| `road-narrows-left` | 24 | 23 | 19 | 1 | 3 | Too few clean samples (23 < 75 minimum threshold). |
| `road-narrows-right` | 28 | 27 | 26 | 1 | 0 | Too few clean samples (27 < 75 minimum threshold). |
| `two-way-traffic` | 37 | 33 | 24 | 3 | 6 | Too few clean samples (33 < 75 minimum threshold). |
