"""Known contact times, short depth gaps and simulated STEP 6 travel times."""

from math import exp
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from rgb_flight import FlightPredictor, PreviewPredictor, ReplayPredictor


def geometry():
    tcp = np.array([[-1., 0., 0., .38], [0., 0., 1., .23],
                    [0., 1., 0., .55], [0., 0., 0., 1.]])
    return dict(face=tcp[:3, 3], normal=tcp[:3, 2], T_base_tcp=tcp,
                object=dict(radius_m=.04, drag_per_s=0.),
                tcp_workspace=dict(x_min_m=0., x_max_m=.58, y_min_m=-.30,
                                   y_max_m=.30, z_min_m=.02))


def observation(t, contact=.45, target=(.38, .23, .55), **changes):
    # Integrate backwards from a known contact, with velocity at contact.
    dt = t-contact
    xyz = np.array(target) + [.1*dt, .04-3*dt, -2.2*dt-4.905*dt**2]
    row = dict(state="separated", xyz=xyz, track_id=1, at_hand=False,
               source="NanoTrack", in_view=True)
    row.update(changes)
    return row


def arc(model, frames=8, **kwargs):
    return [model.update(i/30, observation(i/30, **kwargs), 65.) for i in range(frames)]


class TestPreviewCue(unittest.TestCase):
    def test_confirm_one_frame_earlier_only_in_simulation(self):
        for cls, frame in ((PreviewPredictor, 7), (FlightPredictor, 8)):
            model = cls(geometry())
            cue = observation(0, state="held")
            idle = model.update(0, cue, 55.)
            self.assertEqual((idle["status"], idle["samples"]), ("idle", 0))
            self.assertIsNone(idle["target"])
            cue["xyz"][:] = 0  # The tracker may reuse its input storage.
            fits = [model.update(i/30, observation(i/30), 55.) for i in range(1, frame+1)]
            self.assertTrue(all(p["target"] is None for p in fits[:-1]))
            self.assertEqual([p["stable"] for p in fits[-3:]], [1, 2, 3])
            self.assertTrue(all(p["samples"] == 6 for p in fits[-3:]))
            np.testing.assert_allclose(fits[-1]["target"], [.38, .23, .55], atol=1e-6)
            self.assertAlmostEqual(fits[-1]["contact_s"], .45)

    def test_bad_cue_never_costs_the_current_point(self):
        for changes in (dict(at_hand=True), dict(at_hand=None), dict(state="tracking"),
                        dict(track_id=2), dict(source="template"), dict(in_view=False),
                        dict(xyz=None), dict(xyz=[.3, np.nan, .4]), dict(xyz=[.3, 2.3, .5]),
                        dict(xyz=[.3, 1., .5])):
            with self.subTest(changes=changes):
                model = PreviewPredictor(geometry())
                model.update(0, observation(0, **({"state": "held"} | changes)), 50.)
                fit = model.update(1/30, observation(1/30), 50.)
                self.assertEqual((fit["status"], fit["samples"]), ("collecting", 1))
                self.assertEqual(model.samples[0][0], 1/30)

    def test_cue_expiry_and_interruption(self):
        for dt, age, final in ((0., 50., 50.), (-.01, 50., 50.), (.061, 50., 50.),
                               (.033, 101., 101.), (.033, 50., 101.), (.033, -3., -3.)):
            model = PreviewPredictor(geometry())
            cue = model.update(0, observation(0, state="held"), age)
            model.finish(cue, 0, final)
            self.assertEqual(model.update(dt, observation(dt), 50.)["samples"], 1)
        for changes in (dict(state="held", at_hand=True), dict(state="coasting"),
                        dict(source="template"), dict(xyz=None), dict(in_view=False)):
            model = PreviewPredictor(geometry())
            model.update(0, observation(0, state="held"), 50.)
            model.update(.02, observation(.02, **changes), 50.)
            self.assertEqual(model.update(.04, observation(.04), 50.)["samples"], 1)

    def test_moving_hand_without_a_ballistic_arc(self):
        model = PreviewPredictor(geometry())
        for i in range(12):
            row = observation(i/30, state="held" if i == 0 else "separated", xyz=[.3, 1.5-i*.05, .6])
            fit = model.update(i/30, row, 50.)
            self.assertIsNone(fit["target"])
        self.assertEqual(fit["status"], "non_ballistic")


class TestLateSeparation(unittest.TestCase):
    """AS-04. Measured points kept until the hand evidence confirms the release."""

    def run_both(self, rows, dt=1/30):
        models = FlightPredictor(geometry()), ReplayPredictor(geometry())
        return [[m.update(i*dt, dict(row), 40.) for m in models] for i, row in enumerate(rows)]

    def test_confirms_at_once_and_then_agrees_with_the_unchanged_rules(self):
        noise = np.random.default_rng(3).normal(0., .0005, (12, 3))
        for hand in (True, False):  # evidence of an earlier exposure, or still pending
            rows = [observation(i/30, contact=.60) for i in range(12)]
            for row, error in zip(rows, noise):
                row["xyz"] = row["xyz"]+error
            for row in rows[:8]:
                row.update(state="held", at_hand=hand)
            before, after = zip(*self.run_both(rows))
            self.assertTrue(all(f["status"] == "idle" and f["target"] is None for f in after[:8]))
            self.assertEqual((after[8]["status"], after[8]["replayed"]), ("confirmed", 8))
            self.assertNotIn("confirmed", [f["status"] for f in before])
            np.testing.assert_allclose(after[8]["target"], [.38, .23, .55], atol=.006)
            self.assertTrue(all("replayed" not in f for f in after[9:]))

    def test_same_contact_once_the_unchanged_rules_confirm(self):
        rng = np.random.default_rng(5)
        rows = [observation(i/60, contact=.45) for i in range(24)]
        for row in rows:
            row["xyz"] = row["xyz"]+rng.normal(0., .0015, 3)
        for row in rows[:9]:
            row.update(state="held", at_hand=False)
        compared = 0
        for before, after in self.run_both(rows, 1/60):
            if before["status"] == "confirmed":
                self.assertEqual(after["status"], "confirmed")
                for key in ("target", "contact_s", "uncertainty_m", "velocity", "remaining_ms"):
                    self.assertEqual(before[key], after[key], key)
                compared += 1
        self.assertGreater(compared, 3)

    def test_carried_apple_still_needs_a_ballistic_arc(self):
        rows = [observation(i/30, xyz=[.3, 1.5-.05*i, .6]) for i in range(16)]
        for row in rows[:9]:
            row.update(state="held", at_hand=True)
        self.assertTrue(all(after["target"] is None for _, after in self.run_both(rows)))

    def test_other_identity_old_points_and_gaps_are_not_joined(self):
        def held(i, **changes):
            return observation(i/30, contact=.75, state="held", **changes)

        model = ReplayPredictor(geometry())
        for i in range(8):
            model.update(i/30, held(i, track_id=7), 40.)
        fit = model.update(8/30, observation(8/30, contact=.75), 40.)
        self.assertEqual((fit["samples"], fit.get("replayed")), (1, None))

        model = ReplayPredictor(geometry())
        for i in range(16):
            model.update(i/30, held(i), 40.)
        self.assertLessEqual(16/30-model.recent[0][0], model.HISTORY_S+1/30+1e-9)
        self.assertLessEqual(model.update(16/30, observation(16/30, contact=.75), 40.)["replayed"], 10)
        self.assertFalse(model.recent)

        # A camera gap among the stored exposures discards the returning one and restarts, as usual.
        model = ReplayPredictor(geometry())
        for i in (0, 1, 2, 3, 6, 7):
            model.update(i/30, held(i), 40.)
        fit = model.update(8/30, observation(8/30, contact=.75), 40.)
        self.assertEqual((fit["status"], fit["samples"], fit["replayed"]), ("collecting", 2, 6))

        # A single missing depth is bridged by the existing return check, never filled in.
        model = ReplayPredictor(geometry())
        for i in range(8):
            model.update(i/30, held(i, **(dict(xyz=None, in_view=None) if i == 4 else {})), 40.)
        fit = model.update(8/30, observation(8/30, contact=.75), 40.)
        self.assertEqual(fit["status"], "confirmed")
        self.assertNotIn(4/30, [stamp for stamp, _ in model.samples])

    def test_returned_to_hand_and_late_image(self):
        model = ReplayPredictor(geometry())
        for i in range(8):
            model.update(i/30, observation(i/30, state="held"), 40.)
        self.assertEqual(model.update(8/30, observation(8/30), 120.)["status"], "stale")
        back = model.update(9/30, observation(9/30, state="held", at_hand=True), 40.)
        self.assertEqual((back["status"], back["samples"], len(model.recent)), ("idle", 0, 1))


class TestFlight(unittest.TestCase):
    def test_surface_time_velocity_and_confirmation_at_30hz(self):
        model = FlightPredictor(geometry())
        predictions = arc(model)
        self.assertEqual([p["status"] for p in predictions],
                         ["collecting"]*5 + ["confirming"]*2 + ["confirmed"])
        self.assertTrue(all(p["target"] is None for p in predictions[:-1]))
        last = predictions[-1]
        self.assertEqual(last["stable"], 3)
        self.assertTrue(last["ballistic"])
        self.assertTrue(last["inside_tcp"])
        np.testing.assert_allclose(last["target"], [.38, .23, .55], atol=1e-8)
        np.testing.assert_allclose(last["velocity"], [.1, -3., -2.2+9.81*(.45-7/30)])
        self.assertAlmostEqual(last["az_mps2"], -9.81)
        self.assertAlmostEqual(last["contact_s"], .45)
        self.assertAlmostEqual(last["remaining_ms"], (.45-7/30)*1000 - 65.)
        self.assertAlmostEqual(model.finish(last, 7/30, 70.)["remaining_ms"],
                               (.45-7/30)*1000 - 70.)

    def test_tilted_plane_offset_and_linear_drag(self):
        g = geometry()
        normal = np.array([0., np.sqrt(.99), .1])
        g["normal"] = normal
        g["T_base_tcp"][:3, 1:3] = np.column_stack(([0., -.1, normal[1]], normal))
        g["face"] = g["face"] + .1*normal
        g["object"]["drag_per_s"] = k = .35
        model = FlightPredictor(g)
        target = g["face"] + [.02, 0., 0.]
        for i in range(8):
            t = i/30
            dt = t-.45
            terminal = np.array([0., 0., -9.81/k])
            p = (target + .04*normal + terminal*dt +
                 (np.array([.1, -3., -2.2])-terminal) * (1-exp(-k*dt))/k)
            last = model.update(t, observation(t, xyz=p), 60.)
        self.assertGreater(target[1], .3)
        self.assertEqual(last["status"], "confirmed")  # The corresponding TCP is inside.
        np.testing.assert_allclose(last["target"], target, atol=1e-8)
        self.assertAlmostEqual(last["contact_s"], .45)

    def test_table_boundaries(self):
        for x, z, expected in ((.58, .02, "confirmed"), (.581, .55, "outside_tcp"),
                               (-.001, .55, "outside_tcp"), (.38, .019, "outside_tcp")):
            with self.subTest(x=x, z=z):
                last = arc(FlightPredictor(geometry()), target=(x, .23, z))[-1]
                self.assertEqual(last["status"], expected)
                self.assertEqual(last["inside_tcp"], expected == "confirmed")

    def test_hand_motion_and_receding_object(self):
        for speed, expected in ((0., "slow"), (.8, "slow"), (-1.5, "non_ballistic")):
            model = FlightPredictor(geometry())
            for i in range(12):
                t = i/30
                last = model.update(t, observation(t, xyz=[.3, .95+speed*t, .4+.1*t]), 23.)
                self.assertFalse(last["ballistic"])
                self.assertIsNone(last["target"])
            self.assertEqual(last["status"], expected)

    def test_invalid_observations_drop_confirmed_target_immediately(self):
        for changes, expected in ((dict(state="coasting"), "idle"), (dict(state="held"), "idle"),
                                  (dict(at_hand=True), "idle"), (dict(source="template"), "idle"),
                                  (dict(track_id=None), "idle"), (dict(track_id=2), "collecting"),
                                  (dict(in_view=False), "outside_view"),
                                  (dict(xyz=[.3, np.nan, .4]), "missing_depth"),
                                  (dict(xyz=[.3, 1.6, .4]), "discontinuity")):
            with self.subTest(changes=changes):
                model = FlightPredictor(geometry())
                self.assertEqual(arc(model)[-1]["status"], "confirmed")
                p = model.update(8/30, observation(8/30, **changes), 65.)
                self.assertEqual(p["status"], expected)
                self.assertEqual(p["stable"], 0)
                self.assertIsNone(p["target"])
                self.assertIsNone(p["remaining_ms"])
                self.assertEqual(model.update(.30, observation(.30), 65.)["samples"], 1)

    def test_one_or_two_missing_depths_preserve_only_real_samples(self):
        for gap in (1, 2):
            model = FlightPredictor(geometry())
            self.assertEqual(arc(model, contact=.60)[-1]["status"], "confirmed")
            before = list(model.samples)
            for n in range(gap):
                t = (8+n)/30
                p = model.update(t, observation(t, xyz=None, in_view=None), 50.)
                self.assertEqual(p["status"], "missing_depth")
                self.assertEqual(p["gap_frames"], n+1)
                self.assertEqual(p["stable"], 0)
                self.assertEqual(p["reach_status"], "idle")
                for field in ("target", "time_left_ms", "remaining_ms", "move_m", "required_ms"):
                    self.assertIsNone(p[field])
                self.assertEqual(list(model.samples), before)
            for n in range(3):
                t = (8+gap+n)/30
                p = model.update(t, observation(t, contact=.60), 50.)
                self.assertEqual(p["stable"], n+1)
                self.assertEqual(p["gap_frames"], 0)
                # A one-frame gap leaves space for a seventh real point in
                # the 250 ms window. Two gaps leave only six at 30 Hz.
                self.assertEqual(p["samples"], 7 if gap == 1 else 6)
                self.assertLessEqual(t-model.samples[0][0], .250)
                self.assertTrue(all(s < 8/30 or s >= (8+gap)/30 for s, _ in model.samples))
                self.assertEqual(p["status"], "confirming" if n < 2 else "confirmed")
            for n in range(3, 7):
                t = (8+gap+n)/30
                p = model.update(t, observation(t, contact=.60), 50.)
            self.assertEqual(p["samples"], 6)

    def test_early_gap_starts_fit_at_six_and_keeps_next_observation(self):
        model = FlightPredictor(geometry())
        for i in range(9):
            t = i/30
            data = observation(t, xyz=None, in_view=None) if i == 4 else observation(t)
            p = model.update(t, data, 60.)
            if i >= 6:
                self.assertEqual(p["samples"], min(7, i))
                self.assertEqual(p["stable"], i-5)
                self.assertEqual(p["status"], "confirmed" if i == 8 else "confirming")

    def test_early_gap_at_30hz_does_not_create_fictitious_samples(self):
        model = FlightPredictor(geometry())
        for i in range(8):
            t = i*.03336
            row = observation(t) if i not in (2, 3) else observation(t, xyz=None, in_view=None)
            p = model.update(t, row, 54.)
            if i < 7:
                self.assertFalse(p["ballistic"])
        self.assertEqual(p["samples"], 6)
        self.assertEqual(p["stable"], 1)
        self.assertEqual([t for t, _ in model.samples], [i*.03336 for i in (0, 1, 4, 5, 6, 7)])

    def test_depth_recovery_rejects_jump_timeout_and_track_switch(self):
        for dt, changes, expected in ((.100, dict(xyz=[.55, .50, .48]), "discontinuity"),
                                      (.100, dict(track_id=3), "collecting"),
                                      (.100, dict(xyz=None), "missing_depth"),
                                      (.115, {}, "discontinuity"),
                                      (.100, dict(state="coasting"), "idle"),
                                      (.100, dict(source="template"), "idle"),
                                      (.100, dict(at_hand=True), "idle")):
            with self.subTest(dt=dt, changes=changes):
                model = FlightPredictor(geometry())
                arc(model)
                last = 7/30
                for t in (last+.034, last+.068):
                    model.update(t, observation(t, xyz=None, in_view=None), 55.)
                p = model.update(last+dt, observation(last+dt, **changes), 55.)
                self.assertEqual(p["status"], expected)
                self.assertLessEqual(p["samples"], 1)
                self.assertEqual(p["gap_frames"], 0)
                self.assertEqual(p["reach_status"], "idle")

    def test_fit_keeps_six_recent_points_or_a_full_curvature_baseline(self):
        for hz in (30, 60, 90):
            model = FlightPredictor(geometry())
            for i in range(1+int(.25*hz)):
                t = i/hz
                p = model.update(t, observation(t), 50.)
            self.assertEqual(p["status"], "confirmed")
            self.assertGreaterEqual(t-model.samples[0][0], .100)
            if hz == 30:
                self.assertEqual(p["samples"], 6)
            self.assertAlmostEqual(p["contact_s"], .45)

    def test_status_distinguishes_time_from_confirmation_and_table(self):
        for x, expected in ((.382, "within_time"), (.5, "too_late"), (.60, "outside_tcp")):
            predictions = arc(FlightPredictor(geometry()), target=(x, .23, .55))
            for p in predictions[-3:-1]:
                self.assertEqual(p["reach_status"], "pending")
                self.assertIsNone(p["target"])
                self.assertIsNone(p["remaining_ms"])
                self.assertGreater(p["time_left_ms"], 0.)
            p = predictions[-1]
            self.assertEqual(p["reach_status"], expected)
            self.assertAlmostEqual(p["speed_mps"], np.linalg.norm(p["velocity"]))
            distance = x-.38
            self.assertAlmostEqual(p["move_m"], distance)
            travel = max(1.875*distance/.45, np.sqrt(10/np.sqrt(3)*distance/3.))
            self.assertAlmostEqual(p["required_ms"], 1000*travel+55)
            self.assertAlmostEqual(p["time_left_ms"], p["remaining_ms"])
            seconds = (.45-7/30)-.065-.055
            self.assertAlmostEqual(p["reachable_m"], 3*np.sqrt(3)/10*seconds**2)

    def test_recheck_includes_compute_time_and_reserve_exactly_once(self):
        g = geometry()
        g["workspace"] = dict(max_speed_mps=.4, max_accel_mps2=2., reserve_s=.130)
        model = FlightPredictor(g)
        p = arc(model)[-1]
        self.assertEqual(p["reach_status"], "within_time")
        self.assertAlmostEqual(p["required_ms"], 130., places=3)
        p = model.finish(p, 7/30, 99.)
        self.assertEqual(p["status"], "confirmed")
        self.assertEqual(p["reach_status"], "too_late")
        self.assertEqual(p["reachable_m"], 0.)
        self.assertAlmostEqual(p["time_left_ms"], (.45-7/30)*1000-99.)

    def test_no_motion_budget_survives_expiry_even_when_fit_was_already_late(self):
        model = FlightPredictor(geometry())
        p = arc(model, contact=.28)[-1]
        self.assertEqual(p["reach_status"], "expired")
        updated = model.finish(p, 7/30, 75.)
        self.assertAlmostEqual(updated["time_left_ms"], (.28-7/30)*1000-75.)
        self.assertIsNone(updated["move_m"])
        self.assertIsNone(updated["reachable_m"])
        self.assertIsNone(updated["target"])

    def test_timing_and_expiry_during_processing(self):
        for stamp, age, status in ((.3, 55., "discontinuity"), (.2, 55., "discontinuity"),
                                   (8/30, -3., "stale"), (8/30, 101., "stale")):
            model = FlightPredictor(geometry())
            arc(model)
            p = model.update(stamp, observation(stamp), age)
            self.assertEqual(p["status"], status)
            self.assertEqual(p["samples"], 0)
        for age, expected in ((75., "late"), (105., "stale")):
            model = FlightPredictor(geometry())
            p = arc(model, contact=.30)[-1]
            self.assertEqual(p["status"], "confirmed")
            p = model.finish(p, 7/30, age)
            self.assertEqual(p["status"], expected)
            self.assertEqual(p["reach_status"], "expired" if expected == "late" else "idle")
            self.assertIsNone(p["required_ms"])
            self.assertIsNone(p["contact_s"])
            self.assertIsNone(p["target"])

    def test_unstable_extrapolation_and_passed_plane_hide_numbers(self):
        for delay, expected in ((1.45, "no_intercept"), (.2, "no_intercept"), (.28, "late")):
            last = arc(FlightPredictor(geometry()), contact=delay)[-1]
            self.assertEqual(last["status"], expected)
            self.assertIsNone(last["target"])
        model = FlightPredictor(geometry())
        for i in range(9):
            t = i/30
            row = observation(t, contact=.65)
            row["xyz"][0] += .008*(-1)**i
            p = model.update(t, row, 65.)
        self.assertEqual(p["status"], "uncertain")
        self.assertTrue(p["ballistic"])
        self.assertGreater(p["uncertainty_m"], .023)
        self.assertIsNone(p["target"])


if __name__ == "__main__":
    unittest.main()
