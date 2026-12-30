# Step 2 and 3 notes: what was changed after the first run, and why
- Bug: when the robot changed its mind while moving down, the new smooth path swung through the holder (4 of 1400 runs). Now the
  robot first stops on its old path if it is low between the tools or if the new path would dip. Tests cover many random changes.
  Step 2 was measured again with the fixed robot.
- Scoring of the cost experiment: the first version charged a fixed amount per wrong start. That paid robot C for wrong starts it had
  already corrected after a few milliseconds. Now a loss is the time a run with a wrong start ended later than robot A on the
  same reach, as in the decision rule, and only this loss is multiplied.
- All robots act only after the hand has moved 2 cm. Otherwise a robot that knows the work order could start before any reach.
- Robot B keeps its first guess until the hand has arrived. Robot C may change its mind at every camera frame. So C differs from B
  in two things: when it starts and that it may correct early.
