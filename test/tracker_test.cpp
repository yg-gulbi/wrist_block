#include "wrist_block/tracker.hpp"
#include <gtest/gtest.h>

namespace wrist_block {
namespace {
Geometry example() { return read_geometry("config/demo.yml"); }

Detection ball(const Geometry &g, double t, Vec target, double contact=0.60) {
  const double d = t-contact;
  Vec p = target + g.normal*0.030 + Vec{-2.7, .05, -3.0}*d + Vec{0,0,-4.905}*d*d;
  auto v = g.base_depth.inv()*cv::Vec4d{p[0],p[1],p[2],1};
  return {{v[0],v[1],v[2]}, {}, 0};
}

TEST(Geometry, OpticalAndBaseAxes) {
  auto g = example();
  EXPECT_LT(cv::norm(g.to_base({.016,.080,.206})-g.face), 1e-9);
  EXPECT_LT(cv::norm(g.to_base({.016,.080,.506})-g.face-.30*g.normal), 1e-9);
  EXPECT_THROW(read_geometry("config/demo_camera.yml"), std::exception);
}

TEST(Tracker, TangencyOnTiltedPadWithIrregularFrames) {
  for (double angle : {-0.15,0.,0.24}) {
    auto g = example();
    g.normal = {std::cos(angle),0,std::sin(angle)};
    Vec target = g.face+Vec{0,0.04,0};
    Tracker tracker(g);
    const double epoch = 1798076701.59;
    int plans = 0;
    for (int i=0; i<36; ++i) {
      double t = i/90.0 + ((i%2)*.002);
      Decision d = tracker.update(epoch+t, epoch+t+.010, {ball(g,t,target)});
      if (d.plan) {
        ++plans;
        EXPECT_NEAR(d.plan->contact-epoch, .60, 2e-5);
        EXPECT_LT(cv::norm(d.plan->target-target), .0001);
        EXPECT_GE(d.plan->begin, epoch+t+.009);
        EXPECT_LE(d.plan->begin+d.plan->duration+.055, d.plan->contact);
      }
    }
    EXPECT_EQ(plans, 1);
    EXPECT_TRUE(tracker.done());
  }
}

TEST(Tracker, InvalidFrameClearsPriorTrack) {
  auto g = example();
  for (int problem=0; problem<7; ++problem) {
    SCOPED_TRACE(problem);
    Tracker tracker(g);
    for(int i=0; i<11; ++i) {
      double t = .01*i;
      ASSERT_FALSE(tracker.update(t,t,{ball(g,t,g.face)}).plan);
    }
    auto p = ball(g,.11,g.face);
    Decision d;
    switch(problem) {
      case 0: d = tracker.update(.11,.11,{}); break;
      case 1: d = tracker.update(.11,.11,{p,p}); break;
      case 2: d = tracker.update(.08,.11,{p}); break;
      case 3: d = tracker.update(.11,.19,{p}); break;
      case 4: d = tracker.update(.11,.09,{p}); break;
      case 5: d = tracker.update(NAN,.11,{p}); break;
      default: p.center[1]=NAN; d = tracker.update(.11,.11,{p});
    }
    EXPECT_FALSE(d.estimate);
    EXPECT_FALSE(d.plan);
    for(int i=12; i<21; ++i) {
      double t=.01*i;
      EXPECT_EQ(tracker.update(t,t,{ball(g,t,g.face)}).state, "observing");
    }
  }
}

TEST(Tracker, NoPlanAfterTimeGapOrSuddenJump) {
  auto g = example();
  Tracker tracker(g);
  for (int i=0; i<11; ++i)
    tracker.update(i*.01,i*.01,{ball(g,i*.01,g.face)});
  auto p = ball(g,.19,g.face);
  EXPECT_EQ(tracker.update(.19,.19,{p}).state, "observing");
  p.center[1] += .5;
  EXPECT_EQ(tracker.update(.20,.20,{p}).state, "observing");
}

TEST(Tracker, DoesNotCommitWhenApproachingTooLateOrOutside) {
  auto g = example();
  for (double offset : {.090, .160}) {
    Tracker tr(g);
    Decision d;
    for (int i=0; i<20; ++i) {
      double t = i*.01;
      d = tr.update(t,t+.02,{ball(g,t,g.face+Vec{0,offset,0},.4)});
      ASSERT_FALSE(d.plan);
    }
    ASSERT_TRUE(d.estimate);
    EXPECT_EQ(d.state, offset > .110 ? "outside" : "late");
  }
}

TEST(Tracker, StaticOrRecedingCannotTrigger) {
  auto g = example();
  for (double velocity : {0.,1.5}) {
    Tracker tr(g);
    for(int i=0; i<90; ++i) {
      auto pt = Detection{{0.,0.,.7+velocity*i/90.},{},0};
      ASSERT_FALSE(tr.update(i/90., i/90., {pt}).plan);
    }
  }
}

TEST(Plan, VelocityAndAccelerationAndEndpoints) {
  Limits l;
  for (double d : {0., .005, .10, .25}) {
    double duration = move_time(d,l);
    Plan p{{0,0,0},{0,d,0},.1,duration,1.5};
    EXPECT_EQ(p.position(.1),p.start);
    EXPECT_EQ(p.position(1.5),p.target);
    const double h=1e-4;
    Vec prev{};
    for (double t=.1; t<.101+duration; t+=h) {
      Vec v = (p.position(t+h)-p.position(t))/h;
      EXPECT_LE(cv::norm(v),l.max_speed+1e-6);
      EXPECT_LE(cv::norm(v-prev)/h,l.max_accel+1e-6);
      prev=v;
    }
    EXPECT_LT(cv::norm(prev),1e-6);
  }
}

TEST(Plan, DeadlineRestrictsTheDiskEvenForAnInRangePoint) {
  auto g = read_geometry("config/demo_y.yml");
  const auto &l = g.limits;
  EXPECT_EQ(g.thrower_side, 1);
  EXPECT_DOUBLE_EQ(l.radius, .040);
  ASSERT_TRUE(l.tcp_workspace);
  EXPECT_EQ(reachable_radius(.05,l), 0);
  EXPECT_NEAR(reachable_radius(.40,l), .06185, .00001);
  EXPECT_NEAR(reachable_radius(1.,l), .2268, 1e-10);
  for (double d : {.001, .025, .080, .10, .15})
    EXPECT_NEAR(reachable_radius(move_time(d,l)+l.reserve,l),d,1e-10);
  EXPECT_LT(cv::norm(g.face-Vec(.380,.230,.550)),1e-9);
  EXPECT_LT(cv::norm(g.to_base({.016,.080,.206})-g.face),1e-9);
  EXPECT_LT(cv::norm(g.to_pad({.330,1.230,.600})-Vec(1.,.05,.05)),1e-9);
}

TEST(Workspace, InclusiveTableEdgesAndNoArbitraryCeiling) {
  const auto g = read_geometry("config/demo_y.yml");
  ASSERT_TRUE(g.limits.tcp_workspace);
  auto table = *g.limits.tcp_workspace;
  EXPECT_TRUE(table.contains({0.,-.300,.020}));
  EXPECT_TRUE(table.contains({.580,.300,2.}));
  EXPECT_FALSE(table.contains({.580,.300,.01999}));
  EXPECT_FALSE(table.contains({-.00001,0,.5}));
  EXPECT_FALSE(table.contains({.58001,0,.5}));
  EXPECT_FALSE(table.contains({0.,-.30001,.5}));
  EXPECT_FALSE(table.contains({0.,.30001,.5}));
  EXPECT_FALSE(table.contains({0,0,NAN}));
  table.y_max = table.y_min;
  EXPECT_FALSE(table.valid());
}

TEST(Workspace, TestsRealTcpAtBothEndsOfTheTranslation) {
  auto g = example();
  g.base_tcp = cv::Matx44d::eye();
  (*g.base_tcp)(0,3) = .68;
  (*g.base_tcp)(1,3) = .04;
  (*g.base_tcp)(2,3) = .045;
  g.limits.tcp_workspace = TcpWorkspace{.65,.69,-.2,.070,.020};
  auto decide = [&](double dy, double dz) {
    Tracker tracker(g);
    for (int i=0; i<30; ++i) {
      const double t = i*.01;
      auto d = tracker.update(t,t,{ball(g,t,g.face+Vec{0,dy,dz})});
      if (d.plan || d.state=="outside_tcp") return d.state;
    }
    return std::string("no decision");
  };
  EXPECT_EQ(decide( .030, -.025), "preview");  // TCP exactly on Y and Z limits
  EXPECT_EQ(decide( .031,  .000), "outside_tcp");
  EXPECT_EQ(decide( .000, -.026), "outside_tcp");
  (*g.base_tcp)(2,3) = .019;
  EXPECT_EQ(decide( .000,  .010), "outside_tcp");  // invalid start, valid target
}

TEST(Workspace, LongFlightCanExceedLegacyRadius) {
  auto g = example();
  g.limits.tcp_workspace = TcpWorkspace{0.,.8,-.4,.4,.02};
  Tracker tracker(g);
  // A slower approach permits a 130 mm translation at the same speed limits.
  bool planned = false;
  for (int i=0; i<50; ++i) {
    double t = i*.01, dt = t-.8;
    Vec p = g.face+Vec{.03-1.9*dt,.13,-3.9*dt-4.905*dt*dt};
    auto q = g.base_depth.inv()*cv::Vec4d{p[0],p[1],p[2],1};
    auto d = tracker.update(t,t,{Detection{{q[0],q[1],q[2]}, {}, 0}});
    if (!d.plan) continue;
    EXPECT_NEAR(cv::norm(d.plan->target-g.face), .13, 1e-9);
    EXPECT_GT(d.estimate->reachable, .13);
    planned = true;
  }
  EXPECT_TRUE(planned);
}

TEST(Tracker, NeedsOnePersonAndStableHeldObjectBeforeFlight) {
  auto g = read_geometry("config/demo_y.yml");
  Tracker tr(g);
  Detection p{{0.,0.,1.8},{},0};
  for (int i=0; i<20; ++i)
    EXPECT_EQ(tr.update(i*.01,i*.01,{p},{2,{},true}).state,"waiting_person");
  for (int i=20; i<40; ++i)
    EXPECT_EQ(tr.update(i*.01,i*.01,{p},{1,{},false}).state,"waiting_ball");
  for (int i=40; i<60; ++i)
    EXPECT_FALSE(tr.update(i*.01,i*.01,{p},{1,{},true}).plan);
  ASSERT_TRUE(tr.locked());
  p.center[2] -= .025;
  EXPECT_EQ(tr.update(.60,.60,{p},{1,{},false}).state,"observing");
  p.center[0] += .08;  // plausible speed, incompatible with the initial direction
  EXPECT_EQ(tr.update(.61,.61,{p},{1,{},false}).state,"track_lost");
  EXPECT_FALSE(tr.locked());
  EXPECT_EQ(tr.update(.62,.62,{p},{1,{},false}).state,"waiting_ball");
}

TEST(Tracker, RejectsInvalidObservationAndModelParameters) {
  auto g = read_geometry("config/demo_neg_y.yml");
  ASSERT_EQ(g.thrower_side,-1);
  auto l = g.limits;
  l.drag_per_s = -1;
  EXPECT_THROW(Tracker(g,l), std::invalid_argument);
  l = g.limits;
  l.near_m = l.far_m;
  EXPECT_THROW(Tracker(g,l), std::invalid_argument);
  l = g.limits;
  l.min_height_m = NAN;
  EXPECT_THROW(Tracker(g,l), std::invalid_argument);
}

TEST(Tracker, HeldOnlyDropsOnReleaseAndRequiresFreshHandConfirmation) {
  const auto g = read_geometry("config/demo_y.yml");
  auto hand_geometry = g;
  hand_geometry.held_only = true;
  Tracker held(hand_geometry);
  Tracker full(g);
  Detection apple{{.016, .080, 1.8}, {}, 0};
  int frame = 0;
  auto check = [&](int people, bool at_hand, const char *expected) {
    SCOPED_TRACE(frame);
    const double t = .025 * frame++;
    const Thrower person{people, {}, at_hand};
    const auto d = held.update(t, t, {apple}, person);
    EXPECT_EQ(d.state, expected);
    EXPECT_EQ(held.locked(), d.state == "held");
    EXPECT_FALSE(d.estimate);
    EXPECT_FALSE(d.plan);
    EXPECT_FALSE(held.done());
    if (!full.done()) full.update(t, t, {apple}, person);
  };

  check(0, false, "waiting_person");
  check(2, true, "waiting_person");
  check(1, false, "waiting_ball");
  for (int i=0; i<5; ++i) check(1, true, "acquiring");
  check(1, true, "held");

  // Feed both modes the same throw towards the centre of the +Y pad.
  for (int i=1; i<=12; ++i) {
    const double dt = i*.025;
    apple.center = {.016, .080-4.905*dt*(.6-dt), 1.8-2.59*dt};
    check(1, false, i == 1 ? "track_lost" : "waiting_ball");
  }
  ASSERT_TRUE(full.done());  // The ordinary tracker would have planned this throw.

  for (int i=0; i<5; ++i) check(1, true, "acquiring");
  check(1, true, "held");
  for (int i=0; i<8; ++i) {
    apple.center[2] -= .01;
    check(1, true, "held");
  }
}
}  // namespace
}  // namespace wrist_block
