#include "wrist_block/record.hpp"
#include "held_view.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include <geometry_msgs/msg/point_stamped.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/camera_info.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <sensor_msgs/msg/joint_state.hpp>

namespace fs = std::filesystem;
namespace wrist_block {
using Info = sensor_msgs::msg::CameraInfo;
using Image = sensor_msgs::msg::Image;
using Joint = sensor_msgs::msg::JointState;
using Preview = geometry_msgs::msg::PointStamped;
using Clock = std::chrono::steady_clock;

// No robot command clients. Continue observing the throw after the single
// prediction in held-object mode, but only while the camera stays still.
class Observer : public rclcpp::Node {
 public:
  Observer() : Node("wrist_observe"),
      config_(declare_parameter<std::string>("geometry", "")),
      geometry_(read_geometry(config_)),
      dir_(declare_parameter<std::string>("out", "")), record_(dir_) {
    {
      cv::FileStorage file(config_, cv::FileStorage::READ);
      cv::Mat joints;
      file["joint_reference"] >> joints;
      if (!geometry_.base_tcp || joints.rows != 6 || joints.cols != 1 ||
          joints.type() != CV_64F || !cv::checkRange(joints))
        throw std::runtime_error("Live mode needs geometry and joint_reference from prepare.py");
      for (int i = 0; i < 6; ++i) rest_[i] = joints.at<double>(i);
    }
    limits_ = geometry_.limits;
    limits_.radius = declare_parameter<double>("ball_radius_m", limits_.radius);
    optical_ = declare_parameter<std::string>("optical_frame", "camera_depth_optical_frame");
    if (optical_.empty()) throw std::invalid_argument("No optical frame");
    tracker_.emplace(geometry_, limits_);
    if (declare_parameter<bool>("show_steps", false)) {
      if (!geometry_.held_only) throw std::invalid_argument("show_steps requires held_only: 1");
      view_.emplace();
    }
    if (geometry_.held_only)
      RCLCPP_INFO(get_logger(), "STEP 1-3 only. No flight prediction, point publishers or motion.");
    else if (geometry_.thrower_side && !limits_.tcp_workspace)
      RCLCPP_WARN(get_logger(), "Tracking only: no measured TCP workspace in the pose file.");
    if (limits_.tcp_workspace && !limits_.tcp_workspace->contains(geometry_.tcp_at(geometry_.face)))
      RCLCPP_WARN(get_logger(), "Tracking only: initial TCP outside configured table or below Z limit.");
    fs::copy_file(config_, dir_/"geometry.yml");
    joints_log_.exceptions(std::ios::badbit | std::ios::failbit);
    joints_log_.open(dir_/"joints.csv");
    joints_log_ << "stamp_s,q1,q2,q3,q4,q5,q6,effort1,effort2,effort3,effort4,effort5,effort6\n"
                << std::setprecision(17);
    auto qos = rclcpp::SensorDataQoS().keep_last(1);
    if (!geometry_.held_only) {
      preview_ = create_publisher<Preview>("/wrist_block/preview", 1);
      if (geometry_.thrower_side)
        tracked_ = create_publisher<Preview>("/wrist_block/tracked_object", qos);
    }
    joints_ = create_subscription<Joint>("/dsr01/joint_states", qos, [this](const Joint &j) { joint(j); });
    info_ = create_subscription<Info>("/camera/depth/camera_info", qos, [this](const Info &m) { camera(m); });
    depth_ = create_subscription<Image>("/camera/depth/image_rect_raw", qos,
      [this](Image::ConstSharedPtr f) { image(f); });
    RCLCPP_INFO(get_logger(), "Observation only. Waiting for stationary joints and 10 clear depth frames");
  }

  bool done() const { return done_ || (monitor_until_ && now().seconds() > *monitor_until_+.05); }
  bool planned() const { return tracker_->done(); }
  bool failed() const { return failed_; }

  void save() {
    if (background_.empty()) return;
    if (!cv::imwrite((dir_/"background.png").string(), background_))
      throw std::runtime_error("Failed to save background");
    std::ofstream index;
    index.exceptions(std::ios::badbit | std::ios::failbit);
    index.open(dir_/"frames.csv");
    index << "stamp_s,now_s,file\n" << std::setprecision(17);
    size_t i = 0;
    for (const auto &frame : recent_) {
      auto file = std::to_string(i++)+".png";
      if (!cv::imwrite((dir_/file).string(), frame.depth))
        throw std::runtime_error("Failed to save depth frame");
      index << frame.stamp << ',' << frame.now << ',' << file << '\n';
    }
  }

 private:
  void stop(std::string reason) {
    if (done_) return;
    failed_ = true;
    record_.log(now().seconds(), {}, geometry_, {reason, {}, {}}, 0);
    RCLCPP_ERROR(get_logger(), "Observation stopped: %s", reason.c_str());
    done_ = true;
  }

  void joint(const Joint &m) {
    if (done_) return;
    std::array<double,6> q{}, effort{};
    const double t = rclcpp::Time(m.header.stamp).seconds();
    if (t <= 0 || t < joint_stamp_ || t > now().seconds()+0.002) return stop("bad_joint_stamp");
    bool moving = false;
    for (size_t i=0; i<6; ++i) {
      auto it = std::find(m.name.begin(), m.name.end(), "joint_"+std::to_string(i+1));
      const size_t j = it-m.name.begin();
      if (it == m.name.end() || j >= m.position.size() || !std::isfinite(m.position[j]))
        return stop("bad_joint_state");
      q[i] = m.position[j];
      if (!m.velocity.empty() && (j >= m.velocity.size() || !std::isfinite(m.velocity[j])
                                  || std::abs(m.velocity[j]) > 0.01)) moving = true;
      effort[i] = j < m.effort.size() ? m.effort[j] : NAN;
    }
    joints_log_ << t;
    for (auto value : q) joints_log_ << ',' << value;
    for (auto value : effort) joints_log_ << ',' << value;
    joints_log_ << '\n';
    for (size_t i=0; i<6; ++i)
      if (moving || std::abs(q[i]-rest_[i]) > 0.001) return stop("arm_moved");
    joint_stamp_=t;
    if (pending_ && rclcpp::Time(pending_->header.stamp).seconds() <= t) {
      const auto ready = std::move(pending_);
      image(ready);
    }
  }

  void camera(const Info &m) {
    if (done_) return;
    if (m.header.frame_id != optical_ || m.width > 1920 || m.height > 1080 ||
        m.p[3] != 0 || m.p[7] != 0 || m.p[10] != 1)
      return stop("bad_camera_info");
    const Intrinsics k{int(m.width), int(m.height), m.p[0], m.p[5], m.p[2], m.p[6]};
    if (intrinsics_) {
      if (intrinsics_->width != k.width || intrinsics_->height != k.height ||
          intrinsics_->fx != k.fx || intrinsics_->fy != k.fy ||
          intrinsics_->cx != k.cx || intrinsics_->cy != k.cy)
        stop("camera_changed");
      return;
    }
    detector_.emplace(k, limits_.radius);
    intrinsics_ = k;
    cv::FileStorage f((dir_/"camera.yml").string(), cv::FileStorage::WRITE);
    if (!f.isOpened()) throw std::runtime_error("Cannot save intrinsics");
    f << "width" << k.width << "height" << k.height << "fx" << k.fx << "fy" << k.fy
      << "cx" << k.cx << "cy" << k.cy << "ball_radius_m" << limits_.radius;
  }

  void image(const Image::ConstSharedPtr &frame) {
    if (done_ || !detector_ || joint_stamp_ == 0) return;
    const double stamp = rclcpp::Time(frame->header.stamp).seconds();
    if (frame->header.frame_id != optical_ || frame->encoding != "16UC1" ||
        frame->is_bigendian || int(frame->width) != intrinsics_->width ||
        int(frame->height) != intrinsics_->height || frame->step < 2*frame->width ||
        frame->step%2 || frame->data.size() != size_t(frame->step)*frame->height)
      return stop("bad_frame");
    if (std::abs(stamp-joint_stamp_) > limits_.max_age || std::abs(now().seconds()-joint_stamp_) > 0.050)
      return stop("stale_joints");
    // Wait for a stationary joint measurement at or after exposure. If that
    // measurement is delayed, retain only the newest image, never a FIFO.
    if (stamp > joint_stamp_) {
      pending_ = frame;
      return;
    }
    if (stamp <= image_stamp_) return stop("bad_image_stamp");
    image_stamp_ = stamp;
    cv::Mat z(frame->height, frame->width, CV_16UC1,
              const_cast<unsigned char*>(frame->data.data()), frame->step);
    if (warmup_ < 10) {
      // Keep the nearest valid return of the stationary scene to suppress
      // spurious foreground at depth holes. Zero means no return.
      cv::Mat candidate = z.clone();
      candidate.setTo(65535, z == 0);
      if (background_.empty()) background_ = candidate;
      else cv::min(background_, candidate, background_);
      if (++warmup_ == 10) {
        background_.setTo(0, background_ == 65535);
        detector_->set_background(background_);
        RCLCPP_INFO(get_logger(), "Background captured. %s",
                    geometry_.thrower_side ? "Waiting for a person and a held object" : "Ready for one throw");
      }
      return;
    }
    auto start = Clock::now();
    Thrower thrower;
    auto balls = detector_->detect(z, geometry_.thrower_side ? &thrower : nullptr);
    const double decision_time = now().seconds();
    if (decision_time-joint_stamp_ > 0.050) return stop("stale_joints");
    auto result = tracker_->update(stamp, decision_time, balls, thrower);
    double ms = std::chrono::duration<double, std::milli>(Clock::now()-start).count();
    if (tracked_ && tracker_->locked() && balls.size() == 1) {
      const Vec p = geometry_.to_base(balls.front().center);
      Preview point;
      point.header.frame_id = "base_link";
      point.header.stamp = frame->header.stamp;
      point.point.x = p[0];
      point.point.y = p[1];
      point.point.z = p[2];
      tracked_->publish(point);
    }
    if (geometry_.thrower_side && result.state != last_state_) {
      if (result.state == "waiting_person") RCLCPP_INFO(get_logger(), "STEP 1 | Waiting for one person");
      if (result.state == "waiting_ball") RCLCPP_INFO(get_logger(), "STEP 2 | Waiting for an apple at the hand");
      if (result.state == "acquiring") RCLCPP_INFO(get_logger(), "STEP 2 | Hold still for confirmation");
      if (result.state == "held") RCLCPP_INFO(get_logger(), "STEP 3 | Held object acquired. Tracking.");
      if (result.state == "track_lost") RCLCPP_INFO(get_logger(), "Object track lost.");
      last_state_ = result.state;
    }
    if (result.plan) {
      if (!preview_) return stop("unexpected_plan");
      const auto &plan = *result.plan;
      Preview point;
      point.header.frame_id = "base_link";
      point.header.stamp = rclcpp::Time(int64_t(std::llround(1e9*plan.contact)));
      point.point.x = plan.target[0];
      point.point.y = plan.target[1];
      point.point.z = plan.target[2];
      preview_->publish(point);
      RCLCPP_INFO(get_logger(), "Preview only. Target (m) %.4f %.4f %.4f, ETA %.0f ms",
                  point.point.x, point.point.y, point.point.z, 1e3*(plan.contact-plan.begin));
      if (geometry_.thrower_side) monitor_until_ = plan.contact;
      else done_ = true;
    }
    if (monitor_until_ && (stamp >= *monitor_until_ || result.state == "track_lost"))
      done_ = true;
    record_.log(stamp, balls, geometry_, result, ms, thrower);
    if (view_ && !view_->draw(z, thrower, balls, result, geometry_, 1000*(decision_time-stamp)))
      done_ = true;
    recent_.push_back({stamp, decision_time, z.clone()});
    if (recent_.size() > (geometry_.thrower_side ? 200u : 100u)) recent_.pop_front();
  }

  std::string config_, optical_, last_state_;
  Geometry geometry_;
  fs::path dir_;
  Record record_;
  Limits limits_;
  std::optional<Intrinsics> intrinsics_;
  std::optional<Detector> detector_;
  std::optional<Tracker> tracker_;
  std::optional<HeldView> view_;
  std::optional<double> monitor_until_;
  cv::Mat background_;
  struct Frame { double stamp, now; cv::Mat depth; };
  std::deque<Frame> recent_;
  Image::ConstSharedPtr pending_;
  std::array<double,6> rest_{};
  std::ofstream joints_log_;
  bool done_ = false, failed_ = false;
  double joint_stamp_ = 0, image_stamp_ = 0;
  int warmup_ = 0;
  rclcpp::Publisher<Preview>::SharedPtr preview_, tracked_;
  rclcpp::Subscription<Info>::SharedPtr info_;
  rclcpp::Subscription<Image>::SharedPtr depth_;
  rclcpp::Subscription<Joint>::SharedPtr joints_;
};
}  // namespace wrist_block

int main(int argc, char **argv) try {
  cv::setNumThreads(1);
  rclcpp::init(argc, argv);
  auto node = std::make_shared<wrist_block::Observer>();
  rclcpp::executors::SingleThreadedExecutor executor;
  executor.add_node(node);
  while (rclcpp::ok() && !node->done()) executor.spin_once(std::chrono::milliseconds(100));
  node->save();
  if (rclcpp::ok()) rclcpp::shutdown();
  return node->failed() ? 2 : 0;
} catch (const std::exception &e) {
  std::cerr << "observe: " << e.what() << '\n';
  if (rclcpp::ok()) rclcpp::shutdown();
  return 1;
}
