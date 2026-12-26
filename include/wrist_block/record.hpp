#pragma once

#include <filesystem>
#include <fstream>
#include "wrist_block/tracker.hpp"

namespace wrist_block {
class Record {
 public:
  explicit Record(const std::filesystem::path &dir);
  void log(double stamp, const std::vector<Detection> &balls, const Geometry &geometry,
           const Decision &decision, double elapsed_ms, const Thrower &thrower = {});
 private:
  std::filesystem::path dir_;
  std::ofstream events_;
};
}  // namespace wrist_block
