575 real movements of 15 people, simulated robot, no work order. Means over people, 95% intervals over people.

| robot | people in GRU training | time until the tool is there [s] | wrong tools fetched | wrong starts per run | smallest gap to the hand [m] | slowed by the safety rule [s] | runs completed |
|---|---|---|---|---|---|---|---|
| A waits | - | 2.93 [2.89, 2.97] | 0 | 0.00 [0.00, 0.00] | 0.207 | 0.00 [0.00, 0.00] | 575/575 |
| B first guess | 0 | 2.73 [2.68, 2.78] | 11 | 0.37 [0.34, 0.41] | 0.207 | 0.09 [0.07, 0.11] | 575/575 |
| C belief and cost | 0 | 2.55 [2.54, 2.56] | 0 | 0.05 [0.03, 0.07] | 0.207 | 0.06 [0.04, 0.08] | 575/575 |
| B first guess | 10 | 2.73 [2.68, 2.77] | 10 | 0.39 [0.36, 0.41] | 0.207 | 0.09 [0.07, 0.11] | 575/575 |
| C belief and cost | 10 | 2.55 [2.54, 2.55] | 0 | 0.04 [0.02, 0.07] | 0.207 | 0.06 [0.04, 0.08] | 575/575 |

| paired difference [s] | 0 people | 10 people |
|---|---|---|
| A - C | 0.38 [0.35, 0.42] | 0.38 [0.35, 0.42] |
| B - C | 0.18 [0.14, 0.23] | 0.18 [0.14, 0.22] |
| A - B | 0.20 [0.16, 0.23] | 0.20 [0.16, 0.24] |

C goes if p > 0.39, the limit from step 2. Contacts with table, holder or hand in 0 runs, torque limit reached in 0 runs, of 2875.
