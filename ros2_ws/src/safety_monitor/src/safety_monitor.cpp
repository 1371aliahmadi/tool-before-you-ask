// Watches hand and robot and tells the planner how fast it may move (0 = stop, 1 = full speed).
// Runs 100 times per second. No fresh hand or robot data means: stop.
#include <chrono>
#include <deque>
#include <optional>

#include "geometry_msgs/msg/point_stamped.hpp"
#include "rclcpp/rclcpp.hpp"
#include "safety_monitor/safety_rule.hpp"
#include "tool_interfaces/msg/robot_state.hpp"
#include "tool_interfaces/msg/speed_scale.hpp"

using geometry_msgs::msg::PointStamped;
using tool_interfaces::msg::RobotState;
using tool_interfaces::msg::SpeedScale;

class SafetyMonitor : public rclcpp::Node
{
public:
  SafetyMonitor()
  : Node("safety_monitor")
  {
    max_age_ = declare_parameter("max_age", 0.2);      // older data than this [s] stops the robot
    pub_ = create_publisher<SpeedScale>("speed_scale", 10);
    hand_sub_ = create_subscription<PointStamped>(
      "hand", 10, [this](const PointStamped & m) {
        hands_.push_back(m);
        if (hands_.size() > 6) {hands_.pop_front();}   // now and 5 frames ago, as in the Python version
      });
    robot_sub_ = create_subscription<RobotState>(
      "robot_state", 10, [this](const RobotState & m) {robot_ = m;});
    timer_ = create_wall_timer(std::chrono::milliseconds(10), [this] {tick();});
  }

private:
  double age(const builtin_interfaces::msg::Time & stamp) {return (now() - rclcpp::Time(stamp)).seconds();}

  void tick()
  {
    SpeedScale out;                                     // rate starts at 0 = stop
    const bool fresh = !hands_.empty() && robot_ && age(hands_.back().header.stamp) < max_age_ &&
      age(robot_->header.stamp) < max_age_;
    if (fresh) {
      const auto & a = hands_.front();
      const auto & b = hands_.back();
      const safety::Vec3 hand{b.point.x, b.point.y, b.point.z};
      const double dt = (rclcpp::Time(b.header.stamp) - rclcpp::Time(a.header.stamp)).seconds();
      // the first few frames give no reliable speed: use the 1.6 m/s of the worked example
      out.hand_speed = hands_.size() < 6 || dt <= 0 ? 1.6 :
        std::hypot(b.point.x - a.point.x, b.point.y - a.point.y) / dt;
      out.gap = safety::hand_distance(safety::frames(robot_->q), hand, robot_->tool_length);
      out.rate = safety::allowed_rate(out.gap, out.hand_speed, safety::tip_speed(robot_->q, robot_->dq_plan));
      out.header = b.header;
    } else if (was_fresh_) {
      RCLCPP_WARN(get_logger(), "no fresh data: stop");
    }
    was_fresh_ = fresh;
    pub_->publish(out);
  }

  double max_age_;
  bool was_fresh_ = false;
  std::deque<PointStamped> hands_;
  std::optional<RobotState> robot_;
  rclcpp::Publisher<SpeedScale>::SharedPtr pub_;
  rclcpp::Subscription<PointStamped>::SharedPtr hand_sub_;
  rclcpp::Subscription<RobotState>::SharedPtr robot_sub_;
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<SafetyMonitor>());      // one thread: callbacks never run at the same time
  rclcpp::shutdown();
}
