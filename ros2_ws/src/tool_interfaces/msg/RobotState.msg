std_msgs/Header header
# measured joint angles
float64[7] q
# joint speed the plan would have without slowing down
float64[7] dq_plan
# length of the held tool, 0 = empty gripper
float64 tool_length
