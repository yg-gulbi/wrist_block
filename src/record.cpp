#include "wrist_block/record.hpp"
#include <iomanip>

namespace wrist_block {
Record::Record(const std::filesystem::path &dir) : dir_(dir) {
  if (!std::filesystem::create_directories(dir))
    throw std::runtime_error("Use a new output directory: " + dir.string());
  events_.exceptions(std::ios::badbit | std::ios::failbit);
  events_.open(dir/"decisions.csv");
  events_ << "stamp_s,count,state,x_m,y_m,z_m,target_x,target_y,target_z,contact_s,rms_m,uncertainty_m,processing_ms,"
             "remaining_s,travel_s,reachable_m,person_count,person_x,person_y,person_w,person_h,at_hand,ball_u,ball_v,ball_radius_px,"
             "tcp_target_x_m,tcp_target_y_m,tcp_target_z_m\n"
          << std::setprecision(17);
}

static void xyz(std::ostream &out, Vec p) {
  out << p[0] << ',' << p[1] << ',' << p[2];
}

void Record::log(double stamp, const std::vector<Detection> &balls, const Geometry &geometry,
                 const Decision &decision, double elapsed_ms, const Thrower &thrower) {
  events_ << stamp << ',' << balls.size() << ',' << decision.state << ',';
  if (balls.size() == 1) xyz(events_, geometry.to_base(balls[0].center));
  else events_ << ",,";
  events_ << ',';
  if (auto e = decision.estimate) {
    xyz(events_, e->target);
    events_ << ',' << e->contact << ',' << e->rms << ',' << e->uncertainty;
  } else events_ << ",,,,,";
  events_ << ',' << elapsed_ms << ',';
  if (auto e = decision.estimate)
    events_ << e->remaining << ',' << e->travel << ',' << e->reachable;
  else events_ << ",,";
  events_ << ',' << thrower.count << ',';
  auto r = thrower.bounds;
  if (thrower.count == 1) events_ << r.x << ',' << r.y << ',' << r.width << ',' << r.height;
  else events_ << ",,,";
  events_ << ',' << thrower.at_hand << ',';
  if (balls.size() == 1)
    events_ << balls.front().pixel.x << ',' << balls.front().pixel.y << ',' << balls.front().radius_px;
  else events_ << ",,";
  events_ << ',';
  if (decision.estimate) xyz(events_, geometry.tcp_at(decision.estimate->target));
  else events_ << ",,";
  events_ << '\n';
  if (auto p = decision.plan) {
    std::ofstream out;
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.open(dir_/"plan.csv");
    out << "stamp_s,x_m,y_m,z_m\n" << std::setprecision(17);
    for (int i = 0; p->begin+0.01*i < p->contact-1e-7; ++i) {
      double t = p->begin+0.01*i;
      out << t << ',';
      xyz(out, p->position(t));
      out << '\n';
    }
    out << p->contact << ',';
    xyz(out, p->target);
    out << '\n';
    out.close();
  }
  events_.flush();
}
}  // namespace wrist_block
