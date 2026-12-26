#pragma once

#include <deque>
#include <optional>
#include <string>
#include <opencv2/core.hpp>
#include "wrist_block/detector.hpp"

namespace wrist_block {
using Vec = cv::Vec3d;

// Inclusive TCP envelope in base metres. No imposed ceiling in Z.
struct TcpWorkspace {
  double x_min, x_max, y_min, y_max, z_min;
  bool contains(Vec point) const;
  bool valid() const;
};

struct Limits {
  double radius = 0.030;  // ball radius
  double max_travel = 0.110;  // legacy ball test only
  double max_speed = 0.45;
  double max_accel = 3.0;
  double reserve = 0.055;  // processing, dispatch and settling margin
  double max_age = 0.050;
  double near_m = 0.10, far_m = 1.80, half_width_m = 0.50;
  double min_height_m = -0.35, max_height_m = 0.75;
  double drag_per_s = 0;
  std::optional<TcpWorkspace> tcp_workspace{};
};

struct Geometry {
  cv::Matx44d base_depth;
  Vec face;    // fixed reference point on the resting pad, in base meters
  Vec normal;  // unit vector pointing towards the throwing side
  std::optional<cv::Matx44d> base_tcp;
  Limits limits{};
  int thrower_side = 0;  // ±1 for a held object on the specified Y side
  bool held_only = false;  // STEP 1–3. Never estimate a flight or make a plan.
  Vec to_base(Vec optical) const;
  Vec to_pad(Vec base) const;  // outward normal, horizontal tangent, upward tangent
  Vec tcp_at(Vec pad_center) const;
};
Geometry read_geometry(const std::string &path);
Intrinsics read_intrinsics(const std::string &path);

struct Plan {
  Vec start, target;
  double begin, duration, contact;
  Vec position(double time) const;
};

double move_time(double distance, const Limits &limits);
double reachable_radius(double remaining, const Limits &limits);
struct Estimate {
  Vec target;
  double contact, rms, uncertainty;
  double remaining, travel, reachable;
};
struct Decision {
  std::string state;
  std::optional<Estimate> estimate;
  std::optional<Plan> plan;
};

// Consumes *one throw* from a stationary wrist. A plan is emitted at most once.
// Resetting the arm or observing another throw needs a new tracker and background.
class Tracker {
 public:
  explicit Tracker(Geometry geometry) : Tracker(geometry, geometry.limits) {}
  Tracker(Geometry geometry, Limits limits);
  Decision update(double stamp, double now, const std::vector<Detection> &detections,
                  const Thrower &thrower = {});
  bool done() const { return done_; }
  bool locked() const { return locked_; }
 private:
  struct Sample { double t; Vec p; };
  std::optional<Estimate> predict(double now) const;
  bool free_flight() const;
  void clear();
  Geometry geometry_;
  Limits limits_;
  std::deque<Sample> history_;
  std::optional<Estimate> previous_;
  std::optional<double> last_;
  unsigned stable_ = 0;
  bool done_ = false;
  bool locked_ = false, released_ = false;
  std::optional<Sample> hold_;
  unsigned held_frames_ = 0;
};

}  // namespace wrist_block
