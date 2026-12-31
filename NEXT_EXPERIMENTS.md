# Further experiments (step 9)

**The three robots:** A waits until the hand has arrived. B goes with its very first guess. C decides 30 times per second from how likely each part is and what a wrong start costs, and may correct itself.

## a) The three biggest weaknesses of robot C in our own results
Numbers from `results/step9_weaknesses.txt` (script `scripts/step9_weaknesses.py`) and `results/step3_raw.csv`.
1. **The fetch itself takes longer than the reach.** An undisturbed fetch takes 2.35 s, so even with early starts the person still waits
   1.59 s (fixed order) or 1.75 s (random order) after arriving.
2. **A change of mind.** In these runs C loses 0.60 s (random) or 0.41 s (fixed) against a robot with the right tool from the first start;
   without a change of mind it loses 0.11 s. Few runs: 9 and 13 of 100.
3. **C often starts wrong and switches.** Random order: 74 of 100 runs have at least one wrong start, 19 have two or more (0.33 s lost each).
   And its cost limit hardly matters: following the best guess at every frame (limit 0.14) was as fast (+0.01 s [-0.02, 0.04]).

## b) Five candidates
Searched on 2026-12-30: web search, arXiv, OpenReview, GitHub. Semantic Scholar refused all requests (error 429), so it is NOT covered.
Search words: "human reaching goal prediction commit switch target replanning cost", "proactive robot assistance optimal stopping belief timing act or wait",
"reaching intention prediction distribution shift calibration temperature scaling", "pre-positioning between likely goals ambiguous intent",
"switches target too often intent hysteresis", "goal switching", "anticipatory human robot collaboration". Abstracts were read, not full papers.
Times are estimated computer and build time.

**1. How much of C's gain comes from correcting itself?** C, but its first "go" stays until the hand has arrived.
- Closest: [I've Changed My Mind, arXiv 2511.15914](https://arxiv.org/abs/2511.15914): detects changed goals in a cooking game and beats three goal predictors.
  [AHEAD, arXiv 2607.15172](https://arxiv.org/abs/2607.15172): a state machine keeps robot goals stable while allowing corrective hand movements.
- Ours would add: the time value of correcting against committing, on the same reaches. We did not find this comparison in our search (date and words above).
- Time: 10 minutes. Proves us wrong: committing is as fast as correcting.

**2. Does a switch margin stop needless switching?** C switches only if the other part is clearly more likely than the current one.
- Closest: [MayB](https://github.com/iamnih4l/MayB): a target must be stable for 3 ticks before the first start and 2 ticks for a change.
  [GUIDER, arXiv 2507.10131](https://arxiv.org/abs/2507.10131): reports how stable the predicted intent is, also after a redirection.
- Ours would add: the effect on time, not only on stability. The margin itself is a standard trick.
- Time: 10 minutes. Proves us wrong: fewer switches, but the tool comes later.

**3. Should the limit change during the reach?** Use the saving and loss measured at 25, 50 and 75% instead of one average.
- Closest: [Hoffman and Breazeal 2007](https://doi.org/10.1109/tro.2007.907483): weighs confidence and risk of early actions.
  [Survey on uncertainty-aware proactive systems, arXiv 2612.15787](https://arxiv.org/abs/2612.15787): compares threshold rules, outcome-based rules and deferring.
- Ours would add: a measured example. Time: 30 minutes. Proves us wrong: same time as with one limit (likely, because the limit hardly matters, see weakness 3).

**4. Is "get ready" worth it?** C with and without moving between two likely tools.
- Closest: [AHEAD, arXiv 2607.15172](https://arxiv.org/abs/2607.15172): starts the robot early from the predicted target.
  [Preemptive Motion Planning, arXiv 2203.00156](https://arxiv.org/abs/2203.00156): moves early towards the predicted placement.
- Ours would add: the value of the middle action alone. Time: 10 minutes. Proves us wrong: no difference (likely, C goes 0.39 s after the hand starts, so little time is left for it).

**5. What if real hands move differently from the training reaches?** Test the GRU on reaches with other bends, speeds and noise, and check calibration.
- Closest: [When to Act, arXiv 2601.04982](https://arxiv.org/abs/2601.04982): calibrates an action predictor afterwards and acts only when it is sure.
  [MA-HERP, arXiv 2604.03065](https://arxiv.org/abs/2604.03065): trained on simulated reaching movements, tested under noise.
- Ours would add: the effect of wrong calibration on the arrival time of the tool. Time: 1 hour, better together with the phone videos (step 7).
  Proves us wrong: calibration and time stay the same under shift.

## c) Chosen: 1 and 2, written down BEFORE running
They are the cheapest and test directly why C is good and what its most frequent mistake costs. Same 100 reaches per work order, seeds and
limit (0.39) as step 3, compared with robot C from step 3 run by run, 95% bootstrap interval. One thing changes in each.

| | change | expected | success rule |
|---|---|---|---|
| 1 "commit" | first "go" stays until the hand has arrived | random order: at least 0.3 s slower than C; fixed order: less than 0.1 s slower | "Correcting is the main reason for C's gain" holds if, with a random order, commit - C is above 0 (whole interval) AND at least half of (B - C) |
| 2 "margin" | switch only if the other part is at least 0.20 more likely than the current one | wrong starts per run fall by at least 20% with a random order; time changes by less than 0.05 s | The margin is an improvement only if the tool comes earlier (whole interval below 0) in at least one work order and is not later (whole interval above 0) in the other |

The margin 0.20 is one value chosen without trying others.

## d) Results (run after the plan was committed)
Table: [results/step9_table.md](results/step9_table.md), raw: `results/step9_raw.csv`, script: `scripts/step9_experiments.py`.

**1 "commit": success rule met, but only just.** Random order: 0.40 s slower than C [0.28, 0.53], which is 50.1% [35%, 69%] of C's gain over B. Fixed order: no clear difference,
+0.02 s [-0.04, 0.09], as expected. So with a random order, about half of C's gain comes from correcting itself and about half from not going with the very first guess.
"Main reason" is too strong: the data do not show that correcting matters more than the later start.

**2 "margin": no improvement.** 15% fewer wrong starts with a random order (expected: at least 20%, so this expectation was wrong), and no change in time:
+0.004 s [-0.005, 0.015] random, +0.001 s [-0.010, 0.014] fixed. Needless switches happen early and cost this robot almost nothing.

**Together with the cost experiment of step 3:** if the robot may correct itself at every frame, the exact limit hardly matters in this setup. A robot that
simply follows its best guess all the time was as fast as C. The limit would matter more if a wrong start could not be undone cheaply.
