#include "wrist_block/detector.hpp"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace wrist_block {
namespace {

constexpr int kForegroundGapMm = 15;

// Fit a known-radius sphere on the ray through the silhouette centre. For each
// visible surface point P, solve |t * ray - P| = radius for the farther root.
// A median keeps holes and bad depths near the centre from deciding the result.
double center_depth(const cv::Mat& depth, const cv::Mat& mask, Intrinsics k,
                    const cv::Rect& box, cv::Point2d pixel, double radius) {
  cv::Vec3d ray((pixel.x - k.cx) / k.fx, (pixel.y - k.cy) / k.fy, 1.0);
  ray /= cv::norm(ray);
  std::vector<double> estimates, core, ring;
  int samples = 0;
  for (int y = box.y; y < box.br().y; ++y) {
    const double dy = (y - pixel.y) / (0.3 * box.height);
    if (std::abs(dy) > 1.5) continue;
    const auto* valid = mask.ptr<std::uint8_t>(y);
    const auto* row = depth.ptr<std::uint16_t>(y);
    for (int x = box.x; x < box.br().x; ++x) {
      const double dx = (x - pixel.x) / (0.3 * box.width);
      const double rr = dx*dx + dy*dy;
      if (rr > 2.25) continue;
      if (rr <= 1.0) ++samples;
      if (!valid[x]) continue;
      const double z = row[x] * 0.001;
      const cv::Vec3d point((x - k.cx) * z / k.fx, (y - k.cy) * z / k.fy, z);
      const double along = ray.dot(point);
      // Compare axial range in the central region and in the outer ring.
      // A flat disc can otherwise satisfy the same 2-D silhouette test.
      if (rr < 0.36) core.push_back(along);
      if (rr > 1.44) ring.push_back(along);
      if (rr > 1.0) continue;
      const double disc = radius * radius - (point.dot(point) - along * along);
      if (disc > 0) estimates.push_back((along + std::sqrt(disc)) * ray[2]);
    }
  }
  if (estimates.size() < 5 || estimates.size() < 0.55 * samples) return 0.0;
  auto median = [](std::vector<double> &values) {
    auto mid = values.begin() + values.size() / 2;
    std::nth_element(values.begin(), mid, values.end());
    return *mid;
  };
  if (core.size() < 3 || ring.size() < 5 || median(ring)-median(core) < 0.09*radius)
    return 0.0;
  const double z = median(estimates);
  const double tolerance = std::max(0.30 * radius, 0.003 * z * z);
  const auto inliers = std::count_if(estimates.begin(), estimates.end(),
      [=](double v) { return std::abs(v - z) <= tolerance; });
  return inliers >= 0.75 * estimates.size() ? z : 0.0;
}

// A smaller head above wider shoulders in a single upright foreground blob.
// Estimate dimensions from the depth of the head, not a fixed pixel size.
std::vector<cv::Point> silhouette(const cv::Mat &cleaned, const cv::Mat &depth,
                                  Intrinsics k, Thrower &out) {
  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(cleaned, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
  std::vector<cv::Point> person;
  for (const auto &c : contours) {
    const cv::Rect r = cv::boundingRect(c);
    if (r.height < 60 || r.width < 24 || r.y == 0) continue;
    const auto top = *std::min_element(c.begin(), c.end(),
        [](cv::Point a, cv::Point b) { return a.y < b.y; });
    const double z = depth.at<uint16_t>(top.y+4, top.x)*.001;
    if (z < .75 || z > 3.5 || r.height*z/k.fy < .55 || r.width*z/k.fx > 1.8) continue;
    // Measure only a continuous run crossing the upper body.
    auto width = [&](double below) {
      int y = r.y + cvRound(below*k.fy/z);
      const auto* row = cleaned.ptr<uint8_t>(y);
      int left = top.x, right = top.x;
      while (left > r.x && row[left-1]) --left;
      while (right+1 < r.br().x && row[right+1]) ++right;
      return row[top.x] ? (right-left+1)*z/k.fx : 0.;
    };
    const double head = width(.11), shoulder = width(.36);
    if (head < .10 || head > .28 || shoulder < std::max(.25,1.35*head) || shoulder > .95)
      continue;
    ++out.count;
    out.bounds = r;
    person = c;
  }
  return person;
}

bool near_hand(const cv::Mat &depth, const Detection &ball, const std::vector<cv::Point> &body) {
  // Require visible support immediately behind the object in the same
  // foreground component. A nearby but unconnected flying object cannot arm.
  int supported = 0;
  for (int i=0; i<24; ++i) {
    const double a = i*CV_PI/12;
    const cv::Point p = ball.pixel + 1.25*ball.radius_px*cv::Point2d(std::cos(a),std::sin(a));
    if (!cv::Rect({},depth.size()).contains(p) || cv::pointPolygonTest(body,p,false)<0) continue;
    const double gap = depth.at<uint16_t>(p)*.001 - ball.center[2];
    if (gap >= .005 && gap < .15) ++supported;
  }
  return supported >= 5;
}

}  // namespace

Detector::Detector(Intrinsics intr, double radius_m) : intr_(intr), radius_m_(radius_m) {
  if (intr.width <= 0 || intr.height <= 0 || intr.fx <= 0 || intr.fy <= 0 ||
      !std::isfinite(intr.fx) || !std::isfinite(intr.fy) ||
      !std::isfinite(intr.cx) || !std::isfinite(intr.cy) ||
      !std::isfinite(radius_m) || radius_m <= 0) {
    throw std::invalid_argument("Invalid depth intrinsics or ball radius");
  }
}

void Detector::check_depth(const cv::Mat& depth) const {
  if (depth.type() != CV_16UC1 || depth.cols != intr_.width || depth.rows != intr_.height)
    throw std::invalid_argument("Expected CV_16UC1 depth in mm matching intrinsics");
}

void Detector::set_background(const cv::Mat& depth_mm) {
  check_depth(depth_mm);
  background_ = depth_mm.clone();
  // A new return against open space is a candidate even if the background
  // provided no range there. Holes in the live image never count as evidence.
  background_.setTo(65535, depth_mm == 0);
}

std::vector<Detection> Detector::detect(const cv::Mat& depth_mm, Thrower* thrower) const {
  check_depth(depth_mm);
  if (background_.empty()) throw std::logic_error("Capture the stationary background first");
  cv::Mat difference, mask, cleaned;
  cv::subtract(background_, depth_mm, difference);
  cv::compare(difference, kForegroundGapMm, mask, cv::CMP_GT);
  mask.setTo(0, depth_mm == 0);
  cv::morphologyEx(mask, cleaned, cv::MORPH_CLOSE, cv::Mat());
  cv::morphologyEx(cleaned, cleaned, cv::MORPH_OPEN, cv::Mat());
  std::vector<cv::Point> body;
  if (thrower) {
    *thrower = {};
    body = silhouette(cleaned, depth_mm, intr_, *thrower);
    // Against a palm the two silhouettes can merge. Remove the farther
    // side of a depth step around the object, retaining its curved front.
    cv::Mat nearest, diff;
    depth_mm.copyTo(nearest);
    nearest.setTo(65535, mask == 0);
    cv::erode(nearest, nearest, cv::getStructuringElement(cv::MORPH_RECT,{9,9}));
    cv::subtract(depth_mm, nearest, diff);
    mask.setTo(0, diff > 1000*radius_m_);
    cv::morphologyEx(mask, cleaned, cv::MORPH_CLOSE, cv::Mat());
    cv::morphologyEx(cleaned, cleaned, cv::MORPH_OPEN, cv::Mat());
  }
  std::vector<std::vector<cv::Point>> contours;
  cv::findContours(cleaned, contours, thrower ? cv::RETR_LIST : cv::RETR_EXTERNAL,
                   cv::CHAIN_APPROX_SIMPLE);

  std::vector<Detection> detections;
  for (const auto& contour : contours) {
    if (thrower && cv::contourArea(contour,true) >= 0) continue;  // ignore hole boundaries
    const cv::Rect box = cv::boundingRect(contour);
    if (box.width < 6 || box.height < 6 || box.x == 0 || box.y == 0 ||
        box.br().x >= depth_mm.cols || box.br().y >= depth_mm.rows) continue;
    const auto m = cv::moments(contour);
    const double fill = m.m00 / ((box.width - 1.) * (box.height - 1.));
    const double perimeter = cv::arcLength(contour, true);
    if (fill < 0.55 || fill > 0.94 || 4 * CV_PI * m.m00 < 0.65 * perimeter * perimeter) continue;
    const cv::Point2d pixel(m.m10 / m.m00, m.m01 / m.m00);
    const double z = center_depth(depth_mm, mask, intr_, box, pixel, radius_m_);
    if (z <= radius_m_) continue;

    // Perspective stretches a sphere's silhouette near the image edges. Its
    // ellipse centre is also slightly farther from the principal point.
    const double d = z * z - radius_m_ * radius_m_;
    const double x = (pixel.x - intr_.cx) / intr_.fx * d / z;
    const double y = (pixel.y - intr_.cy) / intr_.fy * d / z;
    const double scale = 2 * radius_m_ / std::sqrt(d);
    const double width = intr_.fx * scale * std::sqrt(1 + x * x / d);
    const double height = intr_.fy * scale * std::sqrt(1 + y * y / d);
    if (std::abs(box.width - width) > 0.30 * width ||
        std::abs(box.height - height) > 0.30 * height) continue;
    detections.push_back({{x, y, z}, {intr_.fx * x / z + intr_.cx, intr_.fy * y / z + intr_.cy},
                          0.5 * std::sqrt(double(box.width) * box.height)});
  }
  if (thrower && thrower->count == 1 && detections.size() == 1)
    thrower->at_hand = near_hand(depth_mm, detections.front(), body);
  return detections;
}

}  // namespace wrist_block
