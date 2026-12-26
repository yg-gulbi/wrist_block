#include <chrono>
#include <iostream>
#include <opencv2/imgcodecs.hpp>
#include "wrist_block/record.hpp"

namespace fs = std::filesystem;
using namespace wrist_block;
using Clock = std::chrono::steady_clock;

int main(int argc, char **argv) try {
  if (argc != 5 && argc != 6) {
    std::cerr << "usage: wrist_replay INPUT_DIR CAMERA.yml GEOMETRY.yml NEW_OUTPUT_DIR [ball_radius_m]\n";
    return 2;
  }
  cv::setNumThreads(1);
  Geometry geometry = read_geometry(argv[3]);
  Limits &limits = geometry.limits;
  cv::FileStorage calibration(argv[2], cv::FileStorage::READ);
  if (!calibration["ball_radius_m"].empty()) limits.radius = double(calibration["ball_radius_m"]);
  if (argc == 6) {
    size_t end;
    limits.radius = std::stod(argv[5], &end);
    if (argv[5][end] != 0) throw std::invalid_argument("Invalid radius");
  }
  const fs::path input(argv[1]);
  Tracker tracker(geometry);
  Detector detector(read_intrinsics(argv[2]), limits.radius);
  detector.set_background(cv::imread((input/"background.png").string(), cv::IMREAD_UNCHANGED));
  std::ifstream frames(input/"frames.csv");
  std::string line;
  std::getline(frames, line);
  if (!line.empty() && line.back() == '\r') line.pop_back();
  const bool recorded_time = line == "stamp_s,now_s,file";
  if (!recorded_time && line != "stamp_s,file")
    throw std::invalid_argument("frames.csv requires stamp_s,[now_s,]file");
  Record record(argv[4]);
  size_t count = 0;
  while (std::getline(frames, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    size_t split;
    double t = std::stod(line, &split);
    if (!std::isfinite(t) || line.at(split) != ',')
      throw std::invalid_argument("Invalid frame timestamp");
    double now = t;
    if (recorded_time) {
      line.erase(0,split+1);
      now = std::stod(line, &split);
      if (!std::isfinite(now) || line.at(split) != ',')
        throw std::invalid_argument("Invalid recorded processing time");
    }
    const fs::path file = line.substr(split+1);
    if (file.has_parent_path() || file.extension() != ".png")
      throw std::invalid_argument("Expected PNG filename in frames.csv");
    auto frame = cv::imread((input/file).string(), cv::IMREAD_UNCHANGED);
    if (frame.empty()) throw std::runtime_error("Cannot read " + file.string());
    auto start = Clock::now();
    Thrower thrower;
    auto balls = detector.detect(frame, geometry.thrower_side ? &thrower : nullptr);
    auto result = tracker.update(t, now, balls, thrower);
    double ms = std::chrono::duration<double, std::milli>(Clock::now()-start).count();
    record.log(t, balls, geometry, result, ms, thrower);
    if (auto p = result.plan)
      std::cout << std::fixed << std::setprecision(6) << "preview only: at " << p->begin << " s, face target " << p->target
                << " m, travel " << p->duration << " s, contact " << p->contact << " s\n";
    ++count;
  }
  if (frames.bad() || !count) throw std::runtime_error("No usable frame sequence");
  std::cout << count << " frames, " << (tracker.done() ? "1 preview" : "no plan") << '\n';
  return 0;
} catch (const std::exception &e) {
  std::cerr << "replay: " << e.what() << '\n';
  return 1;
}
