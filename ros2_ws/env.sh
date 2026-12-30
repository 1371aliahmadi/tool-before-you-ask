# source ros2_ws/env.sh : activates ROS 2 (RoboStack) and this workspace, for bash
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate toolhelper-ros
export PYTHONPATH="$ROOT:$PYTHONPATH" ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=42
[ -f "$ROOT/ros2_ws/install/setup.bash" ] && source "$ROOT/ros2_ws/install/setup.bash"
