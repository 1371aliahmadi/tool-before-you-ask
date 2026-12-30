# The right tool before you ask

A person reaches for one of four parts. Each part needs its own tool, and the tools stand on the robot's side.
The robot watches the hand, guesses the part while the hand is still moving, and decides: wait, get ready, or go.

**Question:** how much time does early guessing save, and when is it better to wait?

**Simulation only:** simulated hand, simulated robot (MuJoCo), simulated camera. This is a re-implementation of known ideas
on a small own setup, not a new method (see [Prior work](#prior-work)). Built with AI assistance (Claude Code).

![one frame of the video](figures/video_frame.png)

Video (60 s, half speed): [video/tool_helper.mp4](video/tool_helper.mp4)

## Answer in short
- **With a random work order**, robot C (belief and cost) has the tool ready after 2.89 s. Waiting takes 3.52 s and going with the
  first guess takes 3.70 s, so an unchecked first guess is no better than waiting.
- **With a fixed work order**, the first guess is already good. Robot C (2.71 s) is not better than the first guess (2.73 s);
  both beat waiting (3.50 s).
- **When is waiting better?** With a random order, waiting beats the first guess as soon as a wrong start costs more than about
  0.6 times the measured value. Robot C stayed faster than waiting up to 4 times the measured cost, the highest value tested.
- **Why is C good?** About half of its gain over the first guess comes from correcting itself while the hand still moves. The exact cost limit hardly
  matters here: a robot that follows its best guess at every frame was as fast as C ([further experiments](NEXT_EXPERIMENTS.md)).

## Results
100 runs per robot and work order, same arm, same planner, same reaches. Mean with 95% bootstrap interval.

| work order | robot | time until the tool is there [s] | wrong tools fetched | smallest gap to the hand [m] |
|---|---|---|---|---|
| fixed | A waits until the hand has arrived | 3.50 [3.46, 3.55] | 0 | 0.195 |
| fixed | B goes with its first guess | 2.73 [2.64, 2.83] | 1 | 0.195 |
| fixed | C belief and cost | 2.71 [2.65, 2.77] | 0 | 0.195 |
| random | A | 3.52 [3.48, 3.56] | 0 | 0.199 |
| random | B | 3.70 [3.52, 3.86] | 13 | 0.199 |
| random | C | 2.89 [2.86, 2.93] | 0 | 0.199 |

Time counts from the moment the hand starts to move. C against B on the same reaches: 0.02 s faster [-0.04, 0.09] with a fixed
order, 0.80 s faster [0.64, 0.96] with a random one. The gap to the hand is the same for all three, because it is smallest at the
handover place, where every robot goes.

![three robots](figures/step3_robots.png)
![cost of a wrong start](figures/step3_cost.png)

**Guessing** (2,000 test reaches, share of right guesses after 25 / 50 / 75% of the reach):

| | 25% | 50% | 75% | calibration error |
|---|---|---|---|---|
| straight line, random order | 52.1% | 71.6% | 96.0% | 0.033 |
| GRU, random order | 55.5% | 81.1% | 99.2% | 0.035 |
| work order only, fixed order | 84.5% | 84.5% | 84.5% | 0.033 |
| GRU + work order, fixed order | 82.7% | 86.9% | 99.1% | 0.012 |

The GRU beats the straight line at every stage, but at 25% only by 3 to 4 points. With a fixed work order, hand motion adds
nothing at 25%. All tables with intervals: [step 1](results/step1_table.md), [step 3](results/step3_table.md), [step 4](results/step4_table.md).

**Finding the tools with an RGB-D camera:** all tools found in 200 layouts at three noise levels, mean error 0.9 to 2.3 mm. Step 3 did not get
slower (differences below 0.01 s, 100 of 100 runs completed). This is an easy scene: known shapes, one colour per tool, upright tools.

**ROS 2:** hand message to robot command 9.0 ms (median), 13.3 ms (95%), 155 ms (worst of 1,216), measured on one laptop from recorded bags.

## Method
```
hand positions 30 Hz -> GRU -> Bayes' rule with the work order -> wait / get ready / go -> motion plan -> torque control -> arm
RGB-D image -> points -> plane -> clusters -> shape fit -> tool positions ---^                  ^-- slow down or stop near the hand
```
| Part | File | What it does |
|---|---|---|
| Reaches | `toolhelper/reaches.py` | smooth (minimum jerk) paths, bends, speeds, 4 mm noise, 15% change their mind |
| Guess | `toolhelper/guess.py` | straight-line baseline and a GRU with 64 units, with temperature scaling |
| Belief, decision | `toolhelper/belief.py` | posterior = work order x motion; go if p > lost / (saved + lost) |
| Kinematics | `toolhelper/kinematics.py` | forward kinematics, Jacobian, damped least squares, written by hand, tested against MuJoCo |
| Motion | `toolhelper/motion.py` | fifth-order polynomials with speed and acceleration limits; a clock that can slow down |
| Control | `toolhelper/control.py` | computed torque with the joint torque limits (mass matrix from MuJoCo) |
| Safety rule | `toolhelper/safety.py` | hand speed x (reaction + stopping time) + robot speed x reaction time + braking distance |
| Camera | `toolhelper/perception.py` | back-projection, plane, DBSCAN, ICP; partly reused from [surgical-tray-3d-perception](https://github.com/1371aliahmadi/surgical-tray-3d-perception) |
| ROS 2 | `ros2_ws/` | hand_tracker, intent, planner (Python), safety_monitor (C++) |
| Holder | `cad/holder.py` | CadQuery, exported as STEP and STL |

**The costs were measured, on reaches not used for testing:** a right start after half of the reach saves 0.56 s, a wrong one loses 0.36 s.
So robot C goes when p > 0.39. In the cost experiment, a run with a wrong start that ends later than waiting would have gets that loss
multiplied by 0.25 to 4, and C uses the matching limit.

## Limits
- No real person, camera or robot. The guess model is trained and tested on the same kind of simulated reach, so its accuracy
  will probably drop on real hands.
- Tools are **fixed to the gripper on contact** (a weld, if the fingers are within 10 x 25 x 15 mm of the grip point). Grasp friction is not simulated, and
  tools do not collide with the holder or each other. A test checks that held tools pass the others with more than 5 cm between their axes.
- The safety distance is a simplified rule and **not a certified safety function**. The hand is one ball; the forearm is ignored.
- Robot C differs from B in two things: when it starts, and that it may correct itself before the hand arrives. Step 3 does not separate them, step 9 does.
- The decision limit uses one average saving and loss (start at 50% of the reach), although both change during the reach.
- The planner stops at every waypoint, so all times are longer than a tuned robot would need.
- The holder is 560 mm long, more than most 3D printers can make in one piece. It was not printed.

## Status
Done: steps 0 to 6, 8 (this README and LEARN.md) and 9 ([further experiments](NEXT_EXPERIMENTS.md)).
**Not done: step 7, real hand paths from own phone videos.** Until then the left side of the video shows the simulated hand.
Run times: [TIMES.md](TIMES.md). What was changed after a first look at results: [step 1](results/step1_notes.md), [step 3](results/step3_notes.md).

## Run it
```bash
conda create -n toolhelper python=3.12 && conda activate toolhelper
pip install -r requirements.txt
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie third_party/mujoco_menagerie
git -C third_party/mujoco_menagerie sparse-checkout set franka_emika_panda      # used: commit 0b8773ab
python -m pytest
python scripts/step1_guess.py && python scripts/step2_costs.py && python scripts/step3_compare.py && python scripts/step4_watch.py
python scripts/step9_weaknesses.py && python scripts/step9_experiments.py
python cad/holder.py && python scripts/make_video.py
```
Seeds are fixed. ROS 2: see [ros2_ws/README.md](ros2_ws/README.md).

## Prior work
Details and differences: [PRIOR_WORK.md](PRIOR_WORK.md).
- Hoffman and Breazeal 2007, [Cost-Based Anticipatory Action Selection for Human-Robot Fluency](https://doi.org/10.1109/tro.2007.907483): weighing the cost of early actions
- [When to Act, arXiv 2601.04982](https://arxiv.org/abs/2601.04982): act only when the calibrated confidence is high
- [AHEAD, arXiv 2607.15172](https://arxiv.org/abs/2607.15172): predict the target from hand motion, start the robot early
- [Proactive Human-Robot Co-Assembly, arXiv 2306.11862](https://arxiv.org/abs/2306.11862): intention prediction with safe control
- Wagner et al. 2024, [robotic scrub nurse](https://doi.org/10.1038/s43856-024-00581-0): predicting the next instrument
- [MayB](https://github.com/iamnih4l/MayB): very close project; no code of it was read or copied
- Related: [arXiv 2503.05301](https://arxiv.org/abs/2503.05301), watching a human hand to learn how a mechanism moves

## Used software
[MuJoCo](https://github.com/google-deepmind/mujoco) (Apache-2.0), Franka model from [mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda) (Apache-2.0, not included here),
[PyTorch](https://pytorch.org) (BSD-3), [Open3D](https://www.open3d.org) (MIT), [CadQuery](https://github.com/CadQuery/cadquery) (Apache-2.0),
[ROS 2 Jazzy](https://docs.ros.org/en/jazzy/) through [RoboStack](https://robostack.github.io), NumPy, SciPy, Matplotlib. Own code: MIT, see LICENSE.
