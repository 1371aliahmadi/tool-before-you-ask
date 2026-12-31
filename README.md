# The right tool before you ask

A robot arm watches a person's hand, guesses which part it is reaching for, and starts to bring the matching tool **before the hand arrives**.

![Robots A, B and C on the same hand movement](figures/three_robots.gif)

*The same recorded hand movement, three robots, real speed. Robot B shows its worst case here: the resting hand moved a little, and B started 3 seconds too early with the wrong tool.*

The hand movements are real (15 people from a public data set). The robot is simulated in MuJoCo.
The method is not new; I rebuilt [known ideas](#prior-work) on a small setup of my own, with AI assistance (Claude Code).

## The idea
Four parts lie on a table. Each part needs its own tool, and the tools stand next to the robot.
Starting early saves time if the guess is right and costs time if it is wrong.
**So when should the robot wait, and when should it go?**

## The three robots
They have the same arm, the same motion and see the same hand. Only the decision is different.

| Robot | What it does | Weak point |
|---|---|---|
| **A: waits** | Starts only when the hand has arrived at a part | Never wrong, but slow |
| **B: first guess** | Goes for its very first guess and keeps it until the hand has arrived | Often starts with the wrong tool |
| **C: decides** | Calculates 30 times per second how likely each part is. Unsure: it waits or moves between the two most likely tools. Sure enough: it goes. If the best guess changes, it changes direction. | More complex |

"Sure enough" means more than 39%. This limit comes from a measurement: a right early start saves 0.56 s, a wrong one costs 0.36 s,
so going early pays off above 0.36 / (0.56 + 0.36) = 0.39.

## Results
Average time from the start of the hand movement until the tool is there:

| Hand movements | A: waits | B: first guess | C: decides |
|---|---|---|---|
| **Real** (575 movements, 15 people) | 2.93 s | 2.73 s | **2.55 s** |
| Simulated, tools needed in random order | 3.52 s | 3.70 s | **2.89 s** |
| Simulated, tools needed in a usual order | 3.50 s | 2.73 s | 2.71 s |

Wrong tools picked up: A and C none. B 11 of 575 (real), 13 of 100 (random order) and 1 of 100 (usual order).

![Time of the three robots for each of the 15 people](figures/step7_robots.png)

**What I learned from it**
- On real hands, robot C was the fastest for all 15 people, on average 0.4 s faster than waiting.
- If the work order is predictable, the simple first guess is as good as C.
- C is better mainly because it keeps watching and corrects itself. The exact limit of 39% hardly matters.
- All 11 wrong tools of B on real hands came from small movements of the resting hand, not from the reach itself.
- The neural network helps only early: after 25% of a real movement it is right in 72% of cases, a simple straight line in 63%. After half, both reach about 99%.

More numbers: [guessing](results/step7_table.md), [robots, real hands](results/step7_replay_table.md), [robots, simulated hands](results/step3_table.md), [further experiments](NEXT_EXPERIMENTS.md).

## How it works
```
hand position -> neural network -> Bayes' rule with the usual work order -> wait / get ready / go -> arm motion
camera image  -> tool positions ------------------------------------------------------------------^
```

| Part | Where | What I used |
|---|---|---|
| Guess the part | `toolhelper/guess.py` | small GRU network, compared with a straight line |
| How sure? Go or wait? | `toolhelper/belief.py` | Bayes' rule, measured time costs |
| Move the arm | `kinematics.py`, `motion.py`, `control.py` in `toolhelper/` | inverse kinematics, smooth motion and torque control, without a robotics library (mass matrix from MuJoCo) |
| Slow down near the hand | `toolhelper/safety.py` | distance rule |
| Find the tools | `toolhelper/perception.py` | simulated RGB-D camera, point clouds; mean error 0.9 to 2.3 mm |
| Run as robot software | `ros2_ws/` | ROS 2, three Python nodes and one C++ node; 9 ms from hand to command (median) |
| Tool holder | `cad/holder.py` | CAD model (CadQuery) |

## Limits
- The robot and the camera are simulated. A tool is attached to the gripper on contact, so real gripping is not tested.
- The recorded people moved a small object quickly in a laboratory and never changed their mind. Real work is harder to predict.
- The distance rule is simple and not a certified safety function.

## Run it
```bash
conda create -n toolhelper python=3.12 && conda activate toolhelper
pip install -r requirements.txt
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie third_party/mujoco_menagerie
git -C third_party/mujoco_menagerie sparse-checkout set franka_emika_panda      # used: commit 0b8773ab
python -m pytest
python scripts/step1_guess.py && python scripts/step2_costs.py && python scripts/step3_compare.py && python scripts/step4_watch.py
python scripts/step9_weaknesses.py && python scripts/step9_experiments.py
# real hands: download the data (1.9 GB, link below) and unpack it so that data/ruhr/Output/measurement exists
python scripts/step7_guess.py develop && python scripts/step7_replay.py develop
python scripts/step7_guess.py test && python scripts/step7_replay.py test
python cad/holder.py && python scripts/make_video.py
```
ROS 2: see [ros2_ws/README.md](ros2_ws/README.md). Longer video (60 s, half speed): [tool_helper.mp4](video/tool_helper.mp4).

## Prior work
More in [PRIOR_WORK.md](PRIOR_WORK.md).
- Hoffman and Breazeal 2007: [weighing the cost of early actions](https://doi.org/10.1109/tro.2007.907483)
- [When to Act](https://arxiv.org/abs/2601.04982) (2026): act only when sure enough
- [AHEAD](https://arxiv.org/abs/2607.15172) (2026): predict the target from hand motion and start the robot early
- [Proactive Human-Robot Co-Assembly](https://arxiv.org/abs/2306.11862) (2023): predict the intention, move safely
- Wagner et al. 2024: [robotic scrub nurse](https://doi.org/10.1038/s43856-024-00581-0) that predicts the next instrument
- [MayB](https://github.com/iamnih4l/MayB): a very similar project; none of its code was read or copied

## Data and software
**Hand data:** Ruhr Hand Motion Catalog by T. Sziburis, S. Blex, T. Glasmachers and I. Iossifidis, 2025 ([paper](https://doi.org/10.1038/s41597-025-05576-7), [data](https://doi.org/10.17605/OSF.IO/J3QC8)), licence [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
Changes: right hand, targets 4 to 7, 30 samples per second, 4 mm noise added, moved into our scene; 25 of 600 test movements left out ([list](results/step7_dropped.csv)).
The data is not in this repository. The authors are not involved in this project and do not endorse it.

**Software:** [MuJoCo](https://github.com/google-deepmind/mujoco) and the Franka model from [mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda) (Apache-2.0), [PyTorch](https://pytorch.org) (BSD-3), [Open3D](https://www.open3d.org) (MIT),
[CadQuery](https://github.com/CadQuery/cadquery) (Apache-2.0), [ROS 2 Jazzy](https://docs.ros.org/en/jazzy/) through [RoboStack](https://robostack.github.io), NumPy, SciPy, Matplotlib. The camera part partly reuses my project [surgical-tray-3d-perception](https://github.com/1371aliahmadi/surgical-tray-3d-perception).
Own code: MIT, see [LICENSE](LICENSE).
