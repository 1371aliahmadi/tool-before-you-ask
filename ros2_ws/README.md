# ROS 2 part (Jazzy, RoboStack in conda, no sudo)

```bash
mamba create -n toolhelper-ros -c robostack-jazzy -c conda-forge --override-channels python=3.12 ros-jazzy-ros-base \
  ros-jazzy-rosbag2 ros-jazzy-launch-testing-ament-cmake compilers cmake ninja pkg-config colcon-common-extensions \
  numpy scipy pytest "pytorch=*=cpu*"
source ros2_ws/env.sh && pip install mujoco==4.2.0
cd ros2_ws && colcon build && cd .. && source ros2_ws/env.sh
ros2 launch tool_nodes tool_helper.launch.py seed:=3        # one run
python ros2_ws/run_once.py 0 10                             # 10 runs, bag, delay
colcon test --packages-select safety_monitor                # C++ unit tests (inside ros2_ws)
python -m pytest ros2_ws/test_system.py                     # the safety node stops without fresh data
```

| node | language | reads | writes |
|---|---|---|---|
| hand_tracker | Python | (simulated reach with camera noise) | /hand 30 Hz, /parts |
| intent | Python | /hand, /parts | /belief |
| planner | Python | /belief, /speed_scale | /joint_command, /robot_state 100 Hz |
| safety_monitor | C++ | /hand, /robot_state | /speed_scale 100 Hz |

The MuJoCo robot runs inside `planner`; there is no real arm. The recorded bag of seed 0 is in `results/bag`.
