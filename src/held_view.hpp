#pragma once

#include "wrist_block/tracker.hpp"
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <algorithm>

namespace wrist_block {

// Called on the observer's single executor thread. Keep all annotations off
// the original depth buffer, which is also used for detection and recording.
class HeldView {
 public:
  HeldView() { cv::namedWindow(window, cv::WINDOW_AUTOSIZE); }
  bool draw(const cv::Mat& z, const Thrower& person, const std::vector<Detection>& balls,
            const Decision& decision, const Geometry& geometry, double age_ms) {
    const bool held = decision.state == "held" && balls.size() == 1;
    const int step = held ? 3 : person.count == 1 ? 2 : 1;
    const int width = std::max(z.cols, 848);
    constexpr int top = 54;
    const int bottom = top + z.rows;
    canvas_.create(bottom + 88, width, CV_8UC3);
    canvas_.setTo(cv::Scalar(45, 32, 18));
    auto view = canvas_(cv::Rect((width - z.cols) / 2, top, z.cols, z.rows));
    z.convertTo(gray_, CV_8U, -210. / 3500., 225.);
    gray_.setTo(0, z == 0);
    cv::cvtColor(gray_, view, cv::COLOR_GRAY2BGR);

    const cv::Scalar cyan(217, 226, 62), orange(48, 162, 255), green(124, 241, 99);
    const cv::Scalar white(255, 255, 255), muted(212, 197, 177);
    if (person.count == 1)
      cv::rectangle(view, person.bounds, cyan, 2, cv::LINE_AA);
    for (const auto& ball : balls) {
      cv::circle(view, ball.pixel, cvRound(ball.radius_px) + 4,
                 held ? green : orange, 2, cv::LINE_AA);
      if (held) cv::drawMarker(view, ball.pixel, green, cv::MARKER_CROSS, 10, 1, cv::LINE_AA);
    }
    auto text = [&](int x, int y, const std::string& s, cv::Scalar color, double size = .53) {
      cv::putText(canvas_, s, {x, y}, cv::FONT_HERSHEY_SIMPLEX, size, color, 1, cv::LINE_AA);
    };
    const char* steps[] = {"STEP 1   Person", "STEP 2   Apple", "STEP 3   Held"};
    for (int i = 0; i < 3; ++i) {
      const int x = 12 + i * 170;
      if (i + 1 == step)
        cv::rectangle(canvas_, {x, 9, 158, 36}, cv::Scalar(95, 107, 4), cv::FILLED);
      text(x + 10, 33, steps[i], i + 1 == step ? white : muted, .50);
    }
    text(width - 282, 33, "VIEW ONLY    Q / Esc to exit", muted);
    text(16, bottom + 24, decision.state, held ? green : white, .60);
    text(222, bottom + 24, cv::format("Person %d", person.count), cyan);
    text(345, bottom + 24, cv::format("Apple %zu", balls.size()), held ? green : orange);
    text(454, bottom + 24, person.at_hand ? "Near hand" : "No hand match", muted);
    text(width - 213, bottom + 24, cv::format("Frame age %.1f ms", age_ms),
         decision.state == "bad_time" ? orange : muted);
    if (held) {
      const auto p = geometry.to_base(balls.front().center) * 1000.;
      text(16, bottom + 61, cv::format("Base (mm)    X %+.1f    Y %+.1f    Z %+.1f",
                                       p[0], p[1], p[2]), green, .65);
    } else {
      text(16, bottom + 61, hint(decision.state), white, .58);
    }
    cv::imshow(window, canvas_);
    const int key = cv::waitKey(1);
    if (key == 'q' || key == 'Q' || key == 27) return false;
    // Some HighGUI backends destroy the native handle on a title-bar close.
    try {
      return cv::getWindowProperty(window, cv::WND_PROP_VISIBLE) > 0;
    } catch (const cv::Exception&) {
      return false;
    }
  }

 private:
  static constexpr auto window = "Wrist depth | STEP 1-3";
  static const char* hint(const std::string& state) {
    if (state == "bad_time") return "Frame timing invalid. Check the camera clock and latency.";
    if (state == "track_lost") return "Track lost. Show the apple at your hand again.";
    if (state == "outside_view") return "Apple outside the configured observation area.";
    if (state == "ambiguous") return "Multiple candidates. Show one apple.";
    if (state == "acquiring") return "Hold still for at least 6 frames and 100 ms.";
    if (state == "waiting_person") return "Keep one person's head and shoulders in view.";
    return "Show one apple in front of your palm. Keep holding it.";
  }

  cv::Mat canvas_, gray_;
};

}  // namespace wrist_block
