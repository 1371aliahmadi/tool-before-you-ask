# Step 7: results against the plan

The [plan](step7_plan.md) was pushed first (commit 8927dc0). Tables: [guessing](step7_table.md), [robots](step7_replay_table.md). Raw: `step7_raw.csv.gz`, `step7_replay_raw.csv`, `step7_dropped.csv`.

| # | question | result on 15 test people, 575 movements | rule met? |
|---|---|---|---|
| 1 | Does a GRU trained only in simulation work on real hands? | 98.6% [97.5, 99.5] right at 50% | yes |
| 2 | Is the GRU better than the straight line? | -0.6 points [-1.7, +0.5] at 50% | **no** |
| 3 | Is the GRU calibrated? | error 0.179 [0.159, 0.197], too unsure. Straight line: 0.017 [0.012, 0.036] | **no** |
| 4 | Do real training movements help? | +0.5 points [+0.03, +1.0] at 50%, 10 against 0 people | only just, too small to matter |
| 5 | Is robot C faster than waiting? | 0.38 s [0.35, 0.42] | yes |
| 6 | Is robot C faster than the first guess? | 0.18 s [0.14, 0.23] | yes |
| 7 | Does the arm stay clear? | 0 contacts in 2,875 runs, all completed | yes |

## What we got wrong
- We expected rule 4 to fail. It is met by 0.03 points. Real data lowers the calibration error from 0.17 to 0.13, already with 2 people, but that is still far from good. Robots B and C were not faster with it.
- At 25% we expected the GRU to lead by about 5 points and were unsure. It leads by 9.2 [4.9, 13.7]. This was not the success rule.

## How to read it
- **The task is easy.** These hands move fast (0.44 s, median) and almost straight. After half of the time a ray is enough. This does not show that a neural network is needed.
- **Why is the GRU too unsure?** Probably because 15% of its simulated people change their mind and the real ones never do. We did not test this.
- **Compare with step 3 only with care.** Reaches here are 25 cm and fast, there about 40 cm and slower.
- The robots use the GRU. The straight line would probably do as well here; we did not run it.

- **Where do B's 11 wrong tools come from?** Found on 2026-12-31 while checking the video. All 11 began 1.0 to 3.8 s before the reach: the
  resting hand moved more than 2 cm and B took this for the start. In all, B started more than 0.1 s too early in 14 of 575 movements.
  Without these 14, B needs 2.70 s (C 2.55 s) and fetches no wrong tool. Robot C never started early.

## Changes after the first test run
Only the text of one table cell ("100% (everyone)" instead of one person's name) and moving some lines into a function for the video. Both raw files stayed identical, checked by checksum.
