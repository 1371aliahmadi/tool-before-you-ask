// Slow down or stop near the hand. Same numbers as toolhelper/safety.py and toolhelper/kinematics.py.
// A simplified rule, NOT a certified safety function.
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>

namespace safety
{
struct Vec3
{
  double x = 0, y = 0, z = 0;
};
inline Vec3 operator+(Vec3 a, Vec3 b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
inline Vec3 operator-(Vec3 a, Vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline Vec3 operator*(double s, Vec3 a) { return {s * a.x, s * a.y, s * a.z}; }
inline double dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline double norm(Vec3 a) { return std::sqrt(dot(a, a)); }

// Position and the three axes of a frame, in the robot base frame.
struct Frame
{
  Vec3 p, ex{1, 0, 0}, ey{0, 1, 0}, ez{0, 0, 1};
};

// Move by `offset` (in the old frame), turn around x, then around the new z.
inline Frame step(const Frame & f, Vec3 offset, double turn_x, double turn_z)
{
  Frame n;
  n.p = f.p + offset.x * f.ex + offset.y * f.ey + offset.z * f.ez;
  const Vec3 y1 = std::cos(turn_x) * f.ey + std::sin(turn_x) * f.ez;
  n.ez = std::cos(turn_x) * f.ez - std::sin(turn_x) * f.ey;
  n.ex = std::cos(turn_z) * f.ex + std::sin(turn_z) * y1;
  n.ey = std::cos(turn_z) * y1 - std::sin(turn_z) * f.ex;
  return n;
}

using Joints = std::array<double, 7>;

// Seven joint frames, the hand frame and the finger tip point of the Franka arm.
inline std::array<Frame, 9> frames(const Joints & q)
{
  const double h = M_PI / 2;
  const std::array<Vec3, 7> offset{{{0, 0, 0.333}, {0, 0, 0}, {0, -0.316, 0}, {0.0825, 0, 0},
    {-0.0825, 0.384, 0}, {0, 0, 0}, {0.088, 0, 0}}};
  const std::array<double, 7> turn{0, -h, h, h, -h, h, h};
  std::array<Frame, 9> out;
  Frame f;
  for (int i = 0; i < 7; ++i) {
    f = step(f, offset[i], turn[i], q[i]);
    out[i] = f;
  }
  out[7] = step(f, {0, 0, 0.107}, 0, -M_PI / 4);
  out[8] = step(out[7], {0, 0, 0.1034}, 0, 0);
  return out;
}

inline double point_to_segment(Vec3 p, Vec3 a, Vec3 b)
{
  const Vec3 d = b - a;
  const double s = std::clamp(dot(p - a, d) / std::max(dot(d, d), 1e-12), 0.0, 1.0);
  return norm(p - a - s * d);
}

constexpr double T_REACT = 0.1, T_STOP = 0.3, BRAKE = 0.075, HAND_RADIUS = 0.05;

// Gap between the hand (a ball) and arm, gripper and held tool (thick lines).
inline double hand_distance(const std::array<Frame, 9> & f, Vec3 hand, double tool_length)
{
  double gap = std::min({point_to_segment(hand, f[3].p, f[4].p) - 0.07, point_to_segment(hand, f[4].p, f[6].p) - 0.07,
      point_to_segment(hand, f[6].p, f[7].p) - 0.06, point_to_segment(hand, f[7].p, f[8].p) - 0.05});
  if (tool_length > 0) {
    gap = std::min(gap, point_to_segment(hand, f[8].p, f[8].p + tool_length * f[8].ez) - 0.015);
  }
  return gap - HAND_RADIUS;
}

// hand speed * (reaction + stopping time) + robot speed * reaction time + braking distance
inline double needed_distance(double v_hand, double v_robot)
{
  return v_hand * (T_REACT + T_STOP) + v_robot * T_REACT + BRAKE;
}

// Speed factor 0..1 so that the needed distance is not larger than the real one.
inline double allowed_rate(double distance, double v_hand, double v_robot)
{
  const double room = distance - needed_distance(v_hand, 0.0);
  if (!(room > 0)) {return 0.0;}      // written this way, a broken number (NaN) also stops the robot
  return std::min(1.0, room / std::max(v_robot * T_REACT, 1e-9));
}

// Speed of the finger tip for joint speeds dq: move the joints a tiny bit and look how far the tip goes.
inline double tip_speed(const Joints & q, const Joints & dq)
{
  const double eps = 1e-5;
  Joints q2 = q;
  for (int i = 0; i < 7; ++i) {q2[i] += eps * dq[i];}
  return norm(frames(q2)[8].p - frames(q)[8].p) / eps;
}
}  // namespace safety
