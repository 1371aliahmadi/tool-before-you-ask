| work order | robot | time until the tool is there [s] | minus C, same reaches [s] | wrong starts per run | wrong tools fetched | completed |
|---|---|---|---|---|---|---|
| fixed | C | 2.71 [2.65, 2.77] |  | 0.38 [0.24, 0.53] | 0 | 100/100 |
| fixed | commit | 2.73 [2.64, 2.83] | 0.021 [-0.042, 0.087] | 0.08 [0.03, 0.14] | 1 | 100/100 |
| fixed | margin | 2.71 [2.65, 2.77] | 0.001 [-0.010, 0.014] | 0.31 [0.19, 0.44] | 0 | 100/100 |
| random | C | 2.89 [2.86, 2.93] |  | 1.02 [0.84, 1.21] | 0 | 100/100 |
| random | commit | 3.30 [3.15, 3.44] | 0.402 [0.276, 0.528] | 0.39 [0.29, 0.49] | 2 | 100/100 |
| random | margin | 2.90 [2.86, 2.94] | 0.004 [-0.005, 0.015] | 0.87 [0.72, 1.03] | 0 | 100/100 |

1 commit: loses 50% of the gain of C over B with a random order. Success rule met: yes.
2 margin: 15% fewer wrong starts with a random order. Success rule met: no.
Contacts in 0, torque limit in 0 of 600 runs.
