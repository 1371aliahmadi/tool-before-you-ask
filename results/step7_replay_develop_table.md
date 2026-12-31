230 real movements of 6 people, simulated robot, no work order. Means over people, 95% intervals over people.

| robot | people in GRU training | time until the tool is there [s] | wrong tools fetched | wrong starts per run | smallest gap to the hand [m] | slowed by the safety rule [s] | runs completed |
|---|---|---|---|---|---|---|---|
| A waits | - | 2.93 [2.90, 2.97] | 0 | 0.00 [0.00, 0.00] | 0.220 | 0.00 [0.00, 0.00] | 230/230 |
| B first guess | 0 | 2.74 [2.69, 2.80] | 4 | 0.42 [0.36, 0.49] | 0.220 | 0.09 [0.06, 0.11] | 230/230 |
| C belief and cost | 0 | 2.55 [2.54, 2.57] | 1 | 0.03 [0.01, 0.06] | 0.220 | 0.05 [0.02, 0.08] | 230/230 |
| B first guess | 10 | 2.76 [2.70, 2.82] | 4 | 0.44 [0.37, 0.51] | 0.209 | 0.09 [0.06, 0.11] | 230/230 |
| C belief and cost | 10 | 2.55 [2.54, 2.57] | 1 | 0.04 [0.02, 0.07] | 0.220 | 0.05 [0.02, 0.08] | 230/230 |

| paired difference [s] | 0 people | 10 people |
|---|---|---|
| A - C | 0.38 [0.34, 0.42] | 0.38 [0.34, 0.42] |
| B - C | 0.19 [0.14, 0.24] | 0.20 [0.15, 0.26] |
| A - B | 0.19 [0.15, 0.24] | 0.18 [0.13, 0.23] |

C goes if p > 0.39, the limit from step 2. Contacts with table, holder or hand in 0 runs, torque limit reached in 0 runs, of 1150.
