# Prior work, and what is not new here

This project is a re-implementation of known ideas on a small own setup. It does not claim a new method.
Read on 2026-12-30: abstracts of the papers, README of the repo (no code of it was read or copied).

| Work | What it does | What we do differently |
|---|---|---|
| [Hoffman and Breazeal 2007, Cost-Based Anticipatory Action Selection](https://doi.org/10.1109/tro.2007.907483) | A robot teammate picks early actions from how sure it is and how risky they are; tested with people and a simulated robot | Same basic idea. We measure the two costs in our own arm simulation and use a hand-motion model for the probability |
| [When to Act, arXiv 2601.04982](https://arxiv.org/abs/2601.04982) | Calibrates the confidence of an action predictor and acts only when it is high (ACT/HOLD), for assistive devices | We take the threshold from measured time gain and loss, and add a middle action "get ready" |
| [AHEAD, arXiv 2607.15172](https://arxiv.org/abs/2607.15172) | Predicts the target object and slot from hand and head motion in VR teleoperation; reports 0.6 s and 1.4 s less robot reaction latency | No teleoperation: the robot brings a second object (a tool). Smaller input (2D hand path), no user study |
| [Proactive Human-Robot Co-Assembly, arXiv 2306.11862](https://arxiv.org/abs/2306.11862) | Intention prediction plus robust safe control on a real Kinova arm; reports about 15-20% better task efficiency | Simulated robot only, and a much simpler speed-and-distance rule without any guarantee |
| [Wagner et al. 2024, robotic scrub nurse](https://doi.org/10.1038/s43856-024-00581-0) | Predicts the next surgical instrument from laparoscopic video; 71.54% anticipated in advance | We predict from hand motion on a table with four parts. No surgical data and no surgical claim |
| [MayB](https://github.com/iamnih4l/MayB) | **Very close.** Hand and body prediction (GRU, TCN, Transformer), calibrated uncertainty with a hold rule, 7-joint arm in MuJoCo, safety supervisor, ROS 2 packages | We compare waiting, guessing and cost-based deciding on the same reaches; the threshold comes from measured costs; tools are found with a simulated RGB-D camera; the safety node is written in C++. Planned, not done yet: real hand paths from own phone videos |

Related, not similar: [A Helping (Human) Hand in Kinematic Structure Estimation, arXiv 2503.05301](https://arxiv.org/abs/2503.05301)
watches a human hand to learn how a mechanism moves. We only share the general thought that a human hand is useful information.

## Not new
- Predicting a reach target early from hand motion, and joining it with task knowledge by Bayes' rule.
- Acting only when the confidence is high enough, and deriving that limit from costs.
- Going to a pose between likely targets first.
- Slowing or stopping a robot from the distance and speed of a person; damped least squares; computed torque control.

## What this repo adds for a reader
A small setup where each piece is short enough to explain, and a paired comparison (same arm, same planner, same reaches)
of three ways to act on a guess.
