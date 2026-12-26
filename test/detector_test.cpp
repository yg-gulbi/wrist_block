#include "wrist_block/detector.hpp"

#include <gtest/gtest.h>
#include <opencv2/imgproc.hpp>

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace wrist_block {
namespace {

constexpr Intrinsics k{848, 480, 425., 426., 424., 240.};
constexpr double radius = 0.03;

cv::Mat background(int mm = 3000) {
  return cv::Mat(k.height, k.width, CV_16UC1, cv::Scalar(mm));
}

// Render the first intersection of each camera ray with an opaque sphere.
void sphere(cv::Mat& frame, cv::Vec3d c, double r = radius) {
  for (int v = 0; v < frame.rows; ++v) {
    auto* row = frame.ptr<std::uint16_t>(v);
    for (int u = 0; u < frame.cols; ++u) {
      const cv::Vec3d ray((u - k.cx) / k.fx, (v - k.cy) / k.fy, 1.);
      const double a = ray.dot(ray);
      const double b = ray.dot(c);
      const double disc = b * b - a * (c.dot(c) - r * r);
      if (disc < 0) continue;
      row[u] = static_cast<std::uint16_t>(std::lround(1000 * (b - std::sqrt(disc)) / a));
    }
  }
}

TEST(Detector, RecoversOpticalCenterAtDifferentRangesAndAngles) {
  Detector detector(k, radius);
  detector.set_background(background());
  for (cv::Vec3d c : {cv::Vec3d{0, 0, 0.32}, {0.23, -0.09, 0.35},
                      {-0.56, 0.12, 0.8}, {0.15, 0.08, 1.2}, {0, 0, 2.3}}) {
    SCOPED_TRACE(c);
    auto frame = background();
    sphere(frame, c);
    const auto result = detector.detect(frame);
    ASSERT_EQ(result.size(), 1u);
    EXPECT_LT(cv::norm(result[0].center - c), 0.003);
    EXPECT_NEAR(result[0].pixel.x, k.cx + k.fx * c[0] / c[2], 0.6);
    EXPECT_NEAR(result[0].pixel.y, k.cy + k.fy * c[1] / c[2], 0.6);
    EXPECT_GT(result[0].radius_px, 4.);
  }
}

TEST(Detector, NoisySurfaceWithMissingCenterAndUnknownBackground) {
  Detector detector(k, radius);
  auto frame = background(0);
  detector.set_background(frame);
  sphere(frame, {0., 0., 1.});
  cv::RNG rng(42);
  for (auto& z : cv::Mat_<std::uint16_t>(frame)) {
    if (z) z = rng.uniform(0, 10) ? z + rng.uniform(-4, 5) : 0;
  }
  cv::circle(frame, {424, 240}, 2, 0, -1);
  const auto result = detector.detect(frame);
  ASSERT_EQ(result.size(), 1u);
  EXPECT_LT(cv::norm(result[0].center - cv::Vec3d(0., 0., 1.)), 0.004);
}

TEST(Detector, ReturnsAllCandidatesForAssociation) {
  Detector detector(k, radius);
  auto frame = background();
  detector.set_background(frame);
  sphere(frame, {-0.2, 0., 1.});
  sphere(frame, {0.2, 0., 1.});
  const auto result = detector.detect(frame);
  ASSERT_EQ(result.size(), 2u);
  EXPECT_LT(result[0].center[0] * result[1].center[0], 0.);
}

TEST(Detector, RejectsHolesSpecklesClippingAndWrongShapeOrSize) {
  Detector detector(k, radius);
  auto frame = background();
  detector.set_background(frame);
  cv::circle(frame, {424, 240}, 13, 970, -1);  // Flat disc
  cv::circle(frame, {120, 100}, 13, 0, -1);
  cv::circle(frame, {180, 100}, 13, 2995, -1);
  cv::circle(frame, {310, 100}, 13, 970, 1);
  cv::rectangle(frame, cv::Rect(440, 95, 26, 26), 970, -1);
  cv::ellipse(frame, {580, 100}, {22, 5}, 0., 0., 360., 970, -1);
  sphere(frame, {-0.99, 0., 1.});
  sphere(frame, {0., 0., 1.}, 0.06);
  cv::RNG rng(13);
  for (int i = 0; i < 200; ++i)
    frame.at<std::uint16_t>(rng.uniform(0, k.height), rng.uniform(0, k.width)) = 500;
  EXPECT_TRUE(detector.detect(frame).empty());
}

TEST(Detector, RequiresValidCalibrationAndDepthFrames) {
  EXPECT_THROW(Detector(k, 0), std::invalid_argument);
  auto bad = k;
  bad.fx = 0;
  EXPECT_THROW(Detector(bad, radius), std::invalid_argument);
  Detector detector(k, radius);
  EXPECT_THROW(detector.detect(background()), std::logic_error);
  EXPECT_THROW(detector.set_background(cv::Mat()), std::invalid_argument);
  detector.set_background(background());
  EXPECT_THROW(detector.detect(cv::Mat(k.height, k.width, CV_8UC1)), std::invalid_argument);
}

}  // namespace
}  // namespace wrist_block
