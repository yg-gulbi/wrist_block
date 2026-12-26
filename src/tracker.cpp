#include "wrist_block/tracker.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>

namespace wrist_block {
namespace {
const Vec gravity{0, 0, -9.81};
constexpr double kMinApproach = 0.20;

// For dv/dt = g - k*v, p(t) = p0 + v0*f(t) + g*h(t). Negative t fits
// measurements before the latest exposure. k=0 recovers the parabola.
struct Flight {
  double f, h;
  Flight(double t, double k) {
    if (k == 0) {
      f = t;
      h = .5*t*t;
    } else {
      f = -std::expm1(-k*t)/k;
      h = std::abs(k*t) < 1e-5 ? t*t*(.5-k*t/6) : (t-f)/k;
    }
  }
};

// Only the approaching branch can hit the front of the pad.
std::optional<double> contact_delay(double d, double v, double a, double k) {
  if (d <= 0 || v >= -kMinApproach) return std::nullopt;
  if (k == 0) {
    const double disc = v*v-2*a*d;
    if (disc <= kMinApproach*kMinApproach) return std::nullopt;
    const double t = 2*d/(std::sqrt(disc)-v);
    if (t > 1.) return std::nullopt;
    return t;
  }
  double lo = 0, hi = 1;
  if (a > 0) hi = std::min(hi, std::log1p(-k*v/a)/k);
  auto gap = [=](double t) {
    Flight step(t,k);
    return d + v*step.f + a*step.h;
  };
  if (gap(hi) > 0) return std::nullopt;
  for (int i=0; i<36; ++i) {
    double t = .5*(lo+hi);
    if (gap(t) > 0) lo = t;
    else hi = t;
  }
  return hi;
}

void read_group(const cv::FileStorage &file, const std::string &key,
                const std::map<std::string, double*> &fields) {
  const auto group = file[key];
  if (group.empty()) return;  // Old recordings have no explicit settings.
  if (!group.isMap()) throw std::invalid_argument("Expected a mapping for " + key);
  for (const auto &item : group) {
    const auto field = fields.find(item.name());
    if (field == fields.end() || (!item.isInt() && !item.isReal()) ||
        !std::isfinite(double(item)))
      throw std::invalid_argument("Invalid setting " + key + "." + item.name());
    *field->second = double(item);
  }
}

cv::Mat checked(const cv::FileStorage &file, const char *key, int rows, int cols) {
  cv::Mat m;
  file[key] >> m;
  if (m.rows != rows || m.cols != cols || m.type() != CV_64F || !cv::checkRange(m))
    throw std::invalid_argument(std::string("Bad matrix: ") + key);
  return m;
}

cv::Matx44d transform(const cv::FileStorage &file, const char *key) {
  cv::Mat m = checked(file, key, 4, 4);
  cv::Mat r = m(cv::Rect(0, 0, 3, 3));
  if (cv::norm(r.t()*r - cv::Mat::eye(3, 3, CV_64F)) > 1e-5 ||
      std::abs(cv::determinant(r)-1.) > 1e-5 ||
      cv::norm(m.row(3) - cv::Mat(cv::Mat::eye(4, 4, CV_64F)).row(3)) > 1e-8 ||
      cv::norm(m(cv::Rect(3, 0, 1, 3))) > 2.)
    throw std::invalid_argument(std::string("Expected rigid transform in meters: ") + key);
  return m;
}

Vec apply(const cv::Matx44d &t, Vec p) {
  auto q = t * cv::Vec4d{p[0], p[1], p[2], 1};
  return {q[0], q[1], q[2]};
}
}  // namespace

Vec Geometry::to_base(Vec p) const { return apply(base_depth, p); }

Vec Geometry::tcp_at(Vec pad_center) const {
  // The pad and TCP undergo exactly the same translation at fixed orientation.
  // Only the synthetic fixture has no measured TCP, coincident with its pad.
  if (!base_tcp) return pad_center;
  return apply(*base_tcp, Vec{}) + (pad_center-face);
}

bool TcpWorkspace::valid() const {
  return std::isfinite(x_min) && std::isfinite(x_max) && x_min < x_max &&
         std::isfinite(y_min) && std::isfinite(y_max) && y_min < y_max &&
         std::isfinite(z_min);
}

bool TcpWorkspace::contains(Vec p) const {
  constexpr double eps = 1e-9;  // only absorb transform roundoff on a boundary
  return p[0] >= x_min-eps && p[0] <= x_max+eps &&
         p[1] >= y_min-eps && p[1] <= y_max+eps &&
         std::isfinite(p[2]) && p[2] >= z_min-eps;
}

Vec Geometry::to_pad(Vec base) const {
  Vec u = Vec{0,0,1}.cross(normal);
  u = cv::norm(u) < 1e-8 ? Vec{0,1,0} : u/cv::norm(u);
  const Vec offset = base - face;
  return {offset.dot(normal), offset.dot(u), offset.dot(normal.cross(u))};
}

Geometry read_geometry(const std::string &path) {
  cv::FileStorage f(path, cv::FileStorage::READ);
  if (!f.isOpened()) throw std::invalid_argument("Cannot read geometry " + path);
  Geometry g{transform(f, "T_base_depth"), checked(f, "face", 3, 1),
             checked(f, "normal", 3, 1), std::nullopt};
  auto &l = g.limits;
  read_group(f, "object", {{"radius_m",&l.radius}, {"drag_per_s",&l.drag_per_s}});
  if (!f["thrower_side"].empty()) {
    const auto side = f["thrower_side"].string();
    if (side != "+Y" && side != "-Y") throw std::invalid_argument("Expected thrower_side +Y or -Y");
    g.thrower_side = side == "+Y" ? 1 : -1;
    if (g.thrower_side*g.normal[1] < .98 || g.thrower_side*g.base_depth(1,2) < .95 ||
        g.base_depth(2,1) > -.95 || g.thrower_side*g.face[1] <= 0)
      throw std::invalid_argument("Check wrist pose, camera up and Y side");
  }
  if (!f["held_only"].empty()) {
    if (!f["held_only"].isInt() || int(f["held_only"]) != 1 || !g.thrower_side)
      throw std::invalid_argument("held_only requires 1 and a Y thrower_side");
    g.held_only = true;
    l.max_age = .100;  // 30 Hz camera latency in the hand observation mode only.
  }
  read_group(f, "observation", {{"near_m",&l.near_m}, {"far_m",&l.far_m},
             {"half_width_m",&l.half_width_m}, {"min_height_m",&l.min_height_m},
             {"max_height_m",&l.max_height_m}});
  read_group(f, "workspace", {{"max_travel_m",&l.max_travel}, {"max_speed_mps",&l.max_speed},
             {"max_accel_mps2",&l.max_accel}, {"reserve_s",&l.reserve}});
  if (!f["tcp_workspace"].empty()) {
    if (!f["workspace"].empty() && !f["workspace"]["max_travel_m"].empty())
      throw std::invalid_argument("tcp_workspace replaces legacy max_travel_m");
    TcpWorkspace w{NAN,NAN,NAN,NAN,NAN};
    read_group(f, "tcp_workspace", {{"x_min_m",&w.x_min}, {"x_max_m",&w.x_max},
               {"y_min_m",&w.y_min}, {"y_max_m",&w.y_max}, {"z_min_m",&w.z_min}});
    if (!w.valid()) throw std::invalid_argument("Missing or reversed tcp_workspace bounds");
    l.tcp_workspace = w;
  }
  if (std::abs(cv::norm(g.normal)-1) > 1e-5 || cv::norm(g.face) > 1.5 ||
      cv::norm(g.face-g.to_base({0,0,0})) > 0.6)
    throw std::invalid_argument("Check pad normal and units (meters)");
  if (!f["T_base_tcp"].empty() || !f["T_tcp_depth"].empty() || !f["pad_offset"].empty()) {
    auto tcp = transform(f, "T_base_tcp");
    auto depth = transform(f, "T_tcp_depth");
    Vec offset = checked(f, "pad_offset", 3, 1);
    if (cv::norm(tcp*depth - g.base_depth) > 1e-5 ||
        cv::norm(apply(tcp,offset) - g.face) > 1e-5 ||
        cv::norm(apply(tcp,{0,0,1})-apply(tcp,{0,0,0})-g.normal) > 1e-5)
      throw std::invalid_argument("Inconsistent hand-eye/TCP/pad transforms");
    g.base_tcp = tcp;
  }
  return g;
}

Intrinsics read_intrinsics(const std::string &path) {
  cv::FileStorage f(path, cv::FileStorage::READ);
  if (!f.isOpened()) throw std::invalid_argument("Cannot read camera model " + path);
  for (auto key : {"width","height","fx","fy","cx","cy"})
    if (f[key].empty()) throw std::invalid_argument(std::string("Missing intrinsic: ") + key);
  return {int(f["width"]), int(f["height"]), double(f["fx"]), double(f["fy"]),
          double(f["cx"]), double(f["cy"])};
}

// Quintic s(q) = 10q^3 - 15q^4 + 6q^5 has peaks 15/8 and 10/sqrt(3)
// for its normalized first and second derivatives.
double move_time(double d, const Limits &l) {
  return std::max(1.875*d/l.max_speed, std::sqrt(10./std::sqrt(3.)*d/l.max_accel));
}

// Invert both quintic peak constraints for the time left after the reserve.
double reachable_radius(double remaining, const Limits &l) {
  const double t = std::max(0., remaining - l.reserve);
  const double by_time = std::min(l.max_speed*t/1.875, l.max_accel*t*t*std::sqrt(3.)/10.);
  return l.tcp_workspace ? by_time : std::min(l.max_travel, by_time);
}

Vec Plan::position(double t) const {
  if (t <= begin) return start;
  if (t >= begin+duration) return target;
  double q = (t-begin)/duration;
  return start + (target-start)*(q*q*q*(10+q*(-15+6*q)));
}

Tracker::Tracker(Geometry geometry, Limits limits) : geometry_(geometry), limits_(limits) {
  if (geometry.held_only && !geometry.thrower_side)
    throw std::invalid_argument("Hand tracking requires a thrower side");
  for (double x : {limits.radius, limits.max_travel, limits.max_speed, limits.max_accel,
                   limits.reserve, limits.max_age, limits.near_m, limits.far_m, limits.half_width_m})
    if (!std::isfinite(x) || x <= 0) throw std::invalid_argument("Invalid model limit");
  if (limits.radius > 0.1 || std::abs(cv::norm(geometry.normal)-1.) > 1e-5)
    throw std::invalid_argument("Invalid ball or pad geometry");
  if (limits.near_m >= limits.far_m || limits.min_height_m >= limits.max_height_m ||
      !std::isfinite(limits.min_height_m) || !std::isfinite(limits.max_height_m))
    throw std::invalid_argument("Invalid observation volume");
  if (!std::isfinite(limits.drag_per_s) || limits.drag_per_s < 0 || limits.drag_per_s > 5)
    throw std::invalid_argument("Invalid linear drag coefficient");
  if (limits.tcp_workspace && !limits.tcp_workspace->valid())
    throw std::invalid_argument("Invalid TCP workspace");
}

void Tracker::clear() {
  history_.clear();
  previous_.reset();
  stable_ = 0;
  hold_.reset();
  held_frames_ = 0;
  locked_ = released_ = false;
}

bool Tracker::free_flight() const {
  // Fit z(t) = z0 + vz*t + az*t²/2 independently of the prediction model.
  // Removing the constant and linear parts of t² isolates the curvature
  // even with non-uniform exposure times. A carried ball can move towards
  // the pad at the correct speed but lacks the expected downward curvature.
  const double origin = history_.back().t;
  double mean = 0;
  for (const auto &s : history_) mean += s.t - origin;
  mean /= history_.size();
  double sum2 = 0, sum3 = 0;
  for (const auto &s : history_) {
    const double t = s.t - origin - mean;
    sum2 += t*t;
    sum3 += t*t*t;
  }
  double sum_qq = 0, sum_qz = 0;
  for (const auto &s : history_) {
    const double t = s.t - origin - mean;
    const double q = t*t - sum2/history_.size() - t*sum3/sum2;
    sum_qq += q*q;
    sum_qz += q*(s.p[2] - history_.back().p[2]);
  }
  return sum_qq > 1e-14 && std::abs(2*sum_qz/sum_qq - gravity[2]) <= 5.0;
}

std::optional<Estimate> Tracker::predict(double now) const {
  // Remove known gravity. Centering the clock at the newest exposure avoids
  // subtracting large squared epoch times in the position/velocity fit.
  const double newest = history_.back().t;
  const double k = limits_.drag_per_s;
  double mt = 0, var = 0, rss = 0;
  Vec mp{}, slope{};
  const double n = history_.size();
  for (const auto &s : history_) {
    Flight step(s.t-newest,k);
    mt += step.f;
    mp += s.p - gravity*step.h;
  }
  mt /= n;
  mp *= 1./n;
  for (const auto &s : history_) {
    Flight step(s.t-newest,k);
    slope += (s.p-gravity*step.h-mp)*(step.f-mt);
    var += (step.f-mt)*(step.f-mt);
  }
  slope *= 1./var;
  Vec p0 = mp-slope*mt;
  for (const auto &s : history_) {
    Flight step(s.t-newest,k);
    Vec r = s.p-p0-slope*step.f-gravity*step.h;
    rss += r.dot(r);
  }

  // The *near surface* of the ball reaches the pad one radius before its center.
  const auto &normal = geometry_.normal;
  const double distance = normal.dot(p0-geometry_.face)-limits_.radius;
  const double v = normal.dot(slope), a = normal.dot(gravity);
  const auto delay = contact_delay(distance,v,a,k);
  if (!delay || !std::isfinite(*delay) || cv::norm(slope) > 12.) return std::nullopt;
  const double dt = *delay;
  const Flight step(dt,k);
  const Vec velocity = slope*std::exp(-k*dt) + gravity*step.f;
  const double approach = -normal.dot(velocity);
  if (approach <= kMinApproach) return std::nullopt;
  const Vec target = p0 + slope*step.f + gravity*step.h - normal*limits_.radius;
  const double rms = std::sqrt(rss/n);
  // Approximate extrapolation error including sensitivity of in-plane position
  // to arrival time. This is a screening heuristic, not a confidence bound.
  const double sigma = std::max(0.0015, std::sqrt(rss/(n-2)));
  const double gain = std::sqrt(1/n + (step.f-mt)*(step.f-mt)/var);
  const double sensitivity = cv::norm(velocity)/approach;
  const double remaining = newest+dt-now;
  return Estimate{target, newest+dt, rms, sigma*gain*sensitivity, remaining,
                  move_time(cv::norm(target-geometry_.face), limits_),
                  reachable_radius(remaining, limits_)};
}

Decision Tracker::update(double stamp, double now, const std::vector<Detection> &balls,
                         const Thrower &thrower) {
  if (done_ && !geometry_.thrower_side) return {"finished", {}, {}};
  if (done_ && !locked_) return {"track_lost", {}, {}};
  if (!std::isfinite(stamp) || !std::isfinite(now) || (last_ && stamp <= *last_) ||
      stamp > now + 0.002 || now-stamp > limits_.max_age) {
    clear();
    return {"bad_time", {}, {}};
  }
  if (last_ && stamp-*last_ > 0.060) {
    const bool lost = locked_;
    clear();
    if (lost) return {"track_lost", {}, {}};
  }
  last_ = stamp;
  if (geometry_.thrower_side && !released_ && thrower.count != 1) {
    clear();
    return {"waiting_person", {}, {}};
  }
  if (balls.size() != 1) {
    const bool lost = locked_;
    clear();
    if (lost) return {"track_lost", {}, {}};
    if (!balls.empty()) return {"ambiguous", {}, {}};
    return {geometry_.thrower_side ? "waiting_ball" : "no_ball", {}, {}};
  }
  Vec p = geometry_.to_base(balls.front().center);
  if (!std::isfinite(cv::norm(p)) || balls.front().center[2] <= 0) {
    clear();
    return {"bad_depth", {}, {}};
  }
  const Vec local = geometry_.to_pad(p);
  if (local[0] < limits_.near_m || local[0] > limits_.far_m ||
      std::abs(local[1]) > limits_.half_width_m ||
      local[2] < limits_.min_height_m || local[2] > limits_.max_height_m) {
    clear();
    return {"outside_view", {}, {}};
  }
  if (!history_.empty() && cv::norm(history_.back().p-p) >
      0.025 + 12.*(stamp-history_.back().t)) {
    const bool lost = locked_;
    clear();
    if (lost) return {"track_lost", {}, {}};
  }
  if (geometry_.thrower_side) {
    if (!locked_) {
      if (!thrower.at_hand) {
        clear();
        return {"waiting_ball", {}, {}};
      }
      if (!hold_ || cv::norm(p-hold_->p) > .030) {
        hold_ = Sample{stamp,p};
        held_frames_ = 0;
      }
      if (++held_frames_ < 6 || stamp-hold_->t < .100) return {"acquiring", {}, {}};
      locked_ = true;
    }
    if (!done_ && thrower.at_hand) {
      released_ = false;
      previous_.reset();
      stable_ = 0;
      history_.assign(1, Sample{stamp,p});
      return {"held", {}, {}};
    }
    if (geometry_.held_only) {
      clear();
      return {"track_lost", {}, {}};
    }
    if (released_ && history_.size() >= 2) {
      // Test continuity against the last two exposures. A lone detection
      // can still belong to a different object inside the broad speed gate.
      const auto &a = history_[history_.size()-2], &b = history_.back();
      Flight back(a.t-b.t,limits_.drag_per_s), next(stamp-b.t,limits_.drag_per_s);
      const Vec velocity = (a.p-b.p-gravity*back.h)/back.f;
      const Vec predicted = b.p + velocity*next.f + gravity*next.h;
      if (cv::norm(p-predicted) > .025 + .4*(stamp-b.t)) {
        clear();
        return {"track_lost", {}, {}};
      }
    }
    released_ = true;
    if (done_) {
      history_.push_back({stamp,p});
      while (history_.size() > 2) history_.pop_front();
      return {"tracking", {}, {}};
    }
  }
  history_.push_back({stamp, p});
  while (stamp-history_.front().t > 0.25) history_.pop_front();
  const double span = stamp-history_.front().t;
  const double approach = geometry_.normal.dot(history_.front().p-p);
  if (span > 0 && approach <= kMinApproach*span) {
    // Retain just the last position as a possible release point.
    previous_.reset();
    stable_ = 0;
    history_.assign(1, Sample{stamp,p});
    return {approach < -kMinApproach*span ? "no_intercept" : "waiting_motion", {}, {}};
  }
  if (history_.size() < 6 || span < 0.10)
    return {"observing", {}, {}};
  if (!free_flight()) {
    previous_.reset();
    stable_ = 0;
    // Slide the minimum fitting window forward while waiting for release.
    history_.pop_front();
    return {"non_ballistic", {}, {}};
  }
  auto fit = predict(now);
  if (!fit || fit->rms > 0.012 || fit->uncertainty > 0.023) {
    previous_.reset();
    stable_ = 0;
    return {fit ? "uncertain" : "no_intercept", fit, {}};
  }
  bool similar = previous_ && cv::norm(previous_->target-fit->target) < 0.012 &&
                 std::abs(previous_->contact-fit->contact) < 0.005;
  stable_ = similar ? stable_+1 : 1;
  previous_ = fit;
  if (stable_ < 3) return {"confirming", fit, {}};
  if (const auto &table = limits_.tcp_workspace) {
    // Straight translation with a monotone quintic blend. This table volume
    // is convex, so checking both endpoints covers the entire TCP segment.
    if (!table->contains(geometry_.tcp_at(geometry_.face)) ||
        !table->contains(geometry_.tcp_at(fit->target)))
      return {"outside_tcp", fit, {}};
  } else if (geometry_.thrower_side) {
    return {"workspace_unset", fit, {}};
  } else if (cv::norm(fit->target-geometry_.face) > limits_.max_travel) {
    return {"outside", fit, {}};
  }
  if (fit->remaining < fit->travel + limits_.reserve)
    return {"late", fit, {}};
  done_ = true;
  return {"preview", fit, Plan{geometry_.face, fit->target, now, fit->travel, fit->contact}};
}
}  // namespace wrist_block
