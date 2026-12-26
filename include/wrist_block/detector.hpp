#pragma once

#include <opencv2/core.hpp>

#include <vector>

namespace wrist_block {

struct Intrinsics {
  int width, height;
  double fx, fy, cx, cy;
};

struct Detection {
  cv::Vec3d center;     // Optical frame, metres. Right, down, forward.
  cv::Point2d pixel;    // Projection of the sphere centre.
  double radius_px;     // Approximate radius of the observed silhouette.
};

// Depth silhouette and proximity cues only. Never a personnel safety sensor.
struct Thrower {
  int count = 0;
  cv::Rect bounds;
  bool at_hand = false;
};

// Both images must be rectified CV_16UC1 depths in mm from the same fixed pose.
class Detector {
 public:
  Detector(Intrinsics intr, double radius_m);
  void set_background(const cv::Mat& depth_mm);
  std::vector<Detection> detect(const cv::Mat& depth_mm, Thrower* thrower = nullptr) const;

 private:
  void check_depth(const cv::Mat& depth_mm) const;
  Intrinsics intr_;
  double radius_m_;
  cv::Mat background_;
};

}  // namespace wrist_block
