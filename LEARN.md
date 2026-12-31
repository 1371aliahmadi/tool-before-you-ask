# Learn this project in 8 pieces

**The three robots:** A waits until the hand has arrived. B goes with its very first guess. C decides 30 times per second from how likely each part is and what a wrong start costs, and may correct itself.

One piece per session: read the lines, explain them in your own words, change one thing, guess what will happen, run it.
Map: hand -> **1 straight line** -> **2 GRU** -> **3 Bayes** -> **4 decision** -> **5 where is the gripper** -> **6 which joint angles** -> **7 motion and torque** -> **8 safety, C++**

## 1. The straight-line guess
**Read:** `toolhelper/guess.py:23` (`line_distance`) and `toolhelper/guess.py:34` (`line_probs`)
**Idea:** draw a ray from the hand in the direction it moves. The part closest to the ray is the best guess.
**By hand:** the hand is at (1.00, 0) and moves straight towards the robot. Part 1 is at (0.85, 0.075): 15 cm ahead and 7.5 cm beside the ray, so d = 0.075.
Part 3 is 22.5 cm beside it. With sigma = 0.0727: exp(-0.075² / (2 · 0.0727²)) = 0.587 and exp(-0.225² / (2 · 0.0727²)) = 0.008.
There are two parts at each distance: 0.587 / (2 · 0.587 + 2 · 0.008) = 0.49 for each near part, 0.007 for each far one.
**Change one thing:** `LAG` from 5 to 2 frames. The direction gets newer but noisier. What happens at 25%?
**Interview:**
1. Why is a simple baseline needed before a neural network?
2. Why measure the direction over 5 frames and not over 1?

## 2. The GRU and calibration
**Read:** `toolhelper/guess.py:44` (`features`), `toolhelper/guess.py:50` (`IntentGRU`), `toolhelper/guess.py:62` (`train_gru`)
**Idea:** a GRU reads one frame after the other and keeps a short memory (64 numbers). Every frame is trained with the part where the hand really ends.
**By hand, calibration:** the model says "80%" 100 times and is right 70 times. The gap in this group is |0.80 - 0.70| = 0.10. The calibration error is the average of
these gaps, weighted by group size. Temperature scaling divides the scores by one number T. Scores (2, 0) give 0.88; with T = 2 they are (1, 0) and give 0.73: same guess, less sure.
**Change one thing:** `N_TRAIN` in `scripts/step1_guess.py` back to 8000. Compare the 25% column.
**Interview:**
1. Why does a decision rule need calibrated probabilities, not only high accuracy?
2. How do you make sure that the network does not see the future?

## 3. Bayes' rule with the work order
**Read:** `toolhelper/belief.py:5` (`bayes`), `toolhelper/reaches.py` (`learn_order`)
**Idea:** before the hand moves, the work order says what is likely. The motion says how well each part fits. Multiply, then divide by the sum.
**By hand:** order (0.5, 0.3, 0.1, 0.1), motion (0.2, 0.6, 0.1, 0.1). Products 0.10, 0.18, 0.01, 0.01, sum 0.30. Belief 0.33, 0.60, 0.03, 0.03. The favourite changes from part 1 to part 2.
**Careful:** the GRU was trained with all parts equally often, so its output can be used as "how well the motion fits". It already sums up the whole motion, so we multiply
with the order once per frame from the start, never on top of the last belief.
**Change one thing:** use the output of `bayes` as the prior of the next frame. The belief gets far too sure. Look at the calibration.
**Interview:**
1. What goes wrong if the same evidence is counted twice?
2. Why does `learn_order` start all counts at 1 and not at 0?

## 4. The decision: wait, get ready, go
**Read:** `toolhelper/belief.py:17` (`go_limit`), `toolhelper/belief.py:22` (`decide`), `scripts/step2_costs.py`
**Idea:** going early wins time if right and loses time if wrong. Go when p · saved > (1 - p) · lost.
**By hand:** measured: saved 0.56 s, lost 0.36 s. Limit = 0.36 / (0.56 + 0.36) = 0.39. With p = 0.60: 0.60 · 0.56 = 0.34 is more than 0.40 · 0.36 = 0.14, so go.
With the example values 0.8 and 1.5 the limit would be 0.65 and the same p = 0.60 means: only get ready.
**Change one thing:** `ready_limit` from 0.8 to 2 (never get ready). Does robot C get slower with a random order?
**Interview:**
1. Robot C is not better than B with a fixed work order. Why is that not surprising?
2. The rule compares "go now" with "wait until the hand has arrived". Which third choice does it ignore?

## 5. Where is the gripper? Forward kinematics and Jacobian
**Read:** `toolhelper/kinematics.py:19` (`_step`), `toolhelper/kinematics.py:28` (`frames`), `toolhelper/kinematics.py:44` (`jacobian`)
**Idea:** the arm is a chain of 7 joints. Multiply the 7 transforms and you know where the finger tips are. Column i of the Jacobian says how the tip moves when only joint i turns.
**By hand:** joint 1 turns around the vertical axis. In the pose `Q_REST` the tip is 0.457 m away from this axis. At 1 rad/s the tip moves 0.457 m/s sideways: exactly the first column.
All joints at 0: the tip is at x = 0.088 and z = 0.333 + 0.316 + 0.384 - 0.107 - 0.103 = 0.823 m.
**Change one thing:** print `np.linalg.svd(jacobian(q))[1]` for `Q_REST` and for `q = 0`. In which pose is one number almost 0?
**Interview:**
1. What does a column of the Jacobian mean?
2. How did you check your own kinematics?

## 6. Which joint angles? Inverse kinematics
**Read:** `toolhelper/kinematics.py:61` (`inverse`)
**Idea:** we know the goal of the tip and need the joint angles. Take a small step that makes the error smaller, and repeat. Damping stops the step from exploding.
**By hand, one joint:** dq = J / (J² + d²) · error, with d = 0.05 and error 0.10. Good pose, J = 0.5: 0.5 / 0.2525 · 0.10 = 0.198 rad. Bad pose, J = 0.01: 0.01 / 0.0026 · 0.10 = 0.385 rad.
Without damping the bad pose would ask for 0.10 / 0.01 = 10 rad.
**Change one thing:** damping 0.05 to 0.5. Count the steps until the goal is reached.
**Interview:**
1. What is a singular pose, and what does the damping cost?
2. The arm has 7 joints for 6 numbers. What do you do with the free one?

## 7. Smooth motion and torque control
**Read:** `toolhelper/motion.py:8` (`Quintic`), `toolhelper/motion.py:46` (`SlowClock`), `toolhelper/control.py:9` (`torque`)
**Idea:** the plan is a fifth-order curve that starts with the current speed and ends at rest. The controller computes the torque that gives exactly the wanted acceleration.
**By hand, time:** a joint must turn 0.6 rad. T = 1.875 · 0.6 / 1.5 = 0.75 s from the speed limit; peak acceleration 5.774 · 0.6 / 0.75² = 6.2 rad/s², below 7, so 0.75 s is fine.
**By hand, torque:** inertia 2, gravity 5 Nm, wanted acceleration 1, position error 0.01 rad, no speed error, no friction: 2 · (1 + 400 · 0.01) + 5 = 15 Nm.
**Change one thing:** remove `data.qfrc_bias` in `control.py`. How far does the arm sag? (`max_error` in the raw results)
**Interview:**
1. Why is KD = 2 · sqrt(KP)?
2. The robot once swung through the holder when it changed its mind while moving down. Why, and how was it fixed? (`toolhelper/robot.py`, `_change_to`)

## 8. Slow down near the hand, and the C++ node
**Read:** `toolhelper/safety.py:12` (`needed_distance`), `toolhelper/safety.py:17` (`allowed_rate`), `ros2_ws/src/safety_monitor/src/safety_monitor.cpp:38` (`tick`)
**Idea:** the free distance must be larger than what hand and robot can cover until the robot stands still. If not, slow down. If there is no fresh data, stop.
**By hand:** hand 1.6 m/s, robot 0.5 m/s: 1.6 · (0.1 + 0.3) + 0.5 · 0.1 + 0.075 = 0.765 m. At a gap of 0.740 m the room for the robot is 0.740 - 0.715 = 0.025 m, so it may move 0.025 / 0.1 = 0.25 m/s: half speed.
**In C++:** `std::optional<RobotState>` = "maybe no message yet". `[this] {tick();}` = a small function that may use this object. `std::deque` = a list that is cheap at both ends (last 6 hand positions).
One thread runs all callbacks, so no lock is needed.
**Change one thing:** `max_age` to 0.02 with `--ros-args -p max_age:=0.02`. The camera sends every 0.033 s. What does the robot do?
**Interview:**
1. Why is this not a certified safety function? Name two missing things.
2. Why does `allowed_rate` in C++ use `!(room > 0)` and not `room <= 0`?

## Extra: real hand movements (step 7)
Learn this after piece 2. The 8 pieces and 16 questions above stay as they are; this adds 2 questions.
**Read:** `toolhelper/real.py:41` (`hold`), `toolhelper/real.py:76` (`segment`), `toolhelper/real.py:108` (`xyz`), `results/step7_plan.md`, `results/step7_notes.md`
**Idea:** the models learned from simulated reaches. Now they guess the target of 15 real people they never saw. Everything they get must come from the past.
**By hand, no future:** the data has 250 samples per second, we take 30. At t = 1/30 s = 0.0333 s: 0.0333 · 250 = 8.33, so we take sample 8 (0.032 s), never sample 9 (0.036 s).
**By hand, why 25% is hard and 50% is easy:** a smooth movement has covered 10% of its way after 25% of the time, and 50% after half of it. On 25 cm that is 2.6 cm and 12.5 cm.
Two neighbouring targets are 22.5° apart, so their paths are 2 · 2.6 · sin(11.25°) = 1.0 cm apart at first, and 4.9 cm later. The noise is 0.4 cm.
**By hand, intervals over people:** 15 people with 38 movements each are not 575 independent examples, because one person moves in one style. So we take one mean per person and
draw 15 people again and again. Fewer independent examples give a wider, more honest interval.
**Change one thing:** replace `R.P_CHANGE` by 0 in `sample_reach` of `real.py`, then train and look at the 6 validation people only (`step7_guess.py develop`, about 15 minutes; save the old result files first). Does the GRU get less unsure?
Do not use the test people for this: they were for one look.
**Interview:**
1. Why were the people split, and not the movements? And why write down the expectations before the test?
2. The neural network was not better than a straight line after half of the movement. What does this say about the task, and what would you test next?
