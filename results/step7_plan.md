# Step 7: what we expect and what counts as success

Written on 2026-12-31 and committed BEFORE the first run on the 15 test people. The numbers behind the expectations come from
the 6 validation people only ([guessing](step7_develop.json), [robots](step7_replay_develop_table.md)).

## Fixed before the test
- **People:** test, training and validation people as in [step7_split.json](step7_split.json), drawn before the data was opened.
  Of the 16 training people, 10 give training movements and 6 are for choices.
- **Data:** exported optical files, right hand, targets 4 to 7, 30 positions per second, always the latest sample and never a later one, plus 4 mm noise.
- **Gaps:** filled only with the last seen position. A movement with a gap longer than 0.1 s is dropped.
- **Dropped too:** object more than 3 cm from the start when the recording begins; main movement does not begin within 3 cm of the start or
  does not end in the target circle (6 cm); on the authors' own list of movements to disregard. All are counted. The guessing table also
  shows the result with the authors' list left in.
- **Start and end of a movement** (hand speed above 5 cm/s) are used for scoring at 25, 50 and 75% of the movement time, and as time zero for the robots.
  The models get the whole recording from its first frame and never see these times (test: `tests/test_real.py`).
- **Frame:** each person is lined up with the start and targets 1, 2, 3, 8, 9. The tested targets 4 to 7 are not used for this.
- **Models:** GRU trained on 40,000 simulated reaches with this layout, seed 0 is the main one. Simulated movement times (0.35 to 1.0 s) and waits (0.3 to 5.5 s) were
  chosen after looking at training people. So "0 people" means no real movement in the training, but not zero knowledge of real timing.
- **Experiment 2:** movements of 0, 2, 5 or 10 people replace 50% of the simulated tracks. This share had the lowest log loss on the validation people (10, 30, 50% tried).
  5 training seeds, for 2 and 5 people each seed draws other people. Calibration temperature always from simulated reaches.
- **Robots:** A, B, C and the limit 0.39 exactly as in steps 2 and 3, no work order. Paths are turned and moved into our scene, **not scaled**: 25 cm fits.
- **Intervals:** 95%, bootstrap over people, every person counts the same.

## Expected, and the rule
| # | question | expected on the test people | counts as success if |
|---|---|---|---|
| 1 | Does a GRU trained only in simulation work on real hands? | 50%: about 99% right | lower end of the interval at 50% is above 90% |
| 2 | Is the GRU better than the straight line? | **No** at 50% and 75%, both near 100%. At 25% about 5 points better, unsure | lower end of the paired difference at 50% is above 0 |
| 3 | Is the GRU calibrated on real hands? | **No.** Error about 0.17: it is too unsure, because 15% of the simulated people change their mind and the real ones never do | error at most 0.05 |
| 4 | Do real training movements help? | **No** for right guesses at 50% (no room). Calibration error a little lower, about 0.13 | lower end of the paired change at 50%, 10 against 0 people, is above 0 |
| 5 | Is robot C faster than waiting? | Yes, by about 0.4 s | lower end of A - C is above 0 |
| 6 | Is robot C faster than the first guess? | Yes, by about 0.2 s | lower end of B - C is above 0 |
| 7 | Does the arm stay clear? | 0 contacts, all runs completed | exactly that |

We expect rules 2, 3 and 4 to fail, and we report them the same way as the others.
