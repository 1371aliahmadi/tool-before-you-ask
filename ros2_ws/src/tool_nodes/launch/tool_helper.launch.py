from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration as Arg
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("seed", default_value="0"),
        DeclareLaunchArgument("robot", default_value="C"),
        DeclareLaunchArgument("order", default_value="random"),
        DeclareLaunchArgument("record", default_value="false"),
        DeclareLaunchArgument("bag", default_value="bag"),
        ExecuteProcess(cmd=["ros2", "bag", "record", "-o", Arg("bag"), "/hand", "/parts", "/belief", "/speed_scale",
                            "/robot_state", "/joint_command"], condition=IfCondition(Arg("record")), output="log"),
        Node(package="safety_monitor", executable="safety_monitor", output="screen"),
        Node(package="tool_nodes", executable="intent", output="screen", parameters=[{"order": Arg("order")}]),
        Node(package="tool_nodes", executable="planner", output="screen", parameters=[{"robot": Arg("robot")}]),
        Node(package="tool_nodes", executable="hand_tracker", output="screen",
             parameters=[{"seed": ParameterValue(Arg("seed"), value_type=int)}]),
    ])
