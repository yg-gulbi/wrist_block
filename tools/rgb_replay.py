#!/usr/bin/env python3
"""Replay saved RGB measurements against the recorded geometry, offline."""

import argparse
from collections import Counter
import csv
from io import StringIO
from itertools import chain
from math import isfinite
from pathlib import Path

import cv2
import numpy as np

from block_preview import BLOCK_FIELDS, BlockPreview
from calibrate import numeric
from contact_fit import ContactPredictor
from prepare import RGB_OBSERVATION
from rgb_flight import FlightPredictor, PreviewPredictor, ReplayPredictor, TIMING_FIELDS
from rgb_motion import MotionPreview, MOTION_FIELDS, motion_values
from rgb_track import in_observation
from tcp_preview import TCP_FIELDS, TCPPreview, tcp_geometry


REQUIRED = set("stamp_s state x_m y_m z_m processing_ms at_hand track_id source in_view age_ms".split())
OUTPUT = ("stamp_s track_id input_state status samples stable ballistic inside_tcp target_x_m target_y_m target_z_m "
          "remaining_ms contact_s rms_m uncertainty_m vx_mps vy_mps vz_mps az_mps2").split()
OUTPUT.extend((*TIMING_FIELDS, *MOTION_FIELDS))


def geometry(path):
    storage = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if not storage.isOpened():
        raise ValueError(f"Cannot read {path}")
    try:
        pose = {key: numeric(storage.getNode(key).mat(), (3, 1), key) for key in ("face", "normal")}
        pose["T_base_tcp"] = numeric(storage.getNode("T_base_tcp").mat(), (4, 4), "T_base_tcp")
        node = storage.getNode("T_base_color")
        if not node.empty():
            pose["T_base_color"] = numeric(node.mat(), (4, 4), "T_base_color")
        for section, keys in (("object", "radius_m drag_per_s"),
                              ("observation", "near_m far_m half_width_m min_height_m max_height_m"),
                              ("tcp_workspace", "x_min_m x_max_m y_min_m y_max_m z_min_m"),
                              ("workspace", "max_speed_mps max_accel_mps2 reserve_s")):
            group = storage.getNode(section)
            if section == "workspace":
                if section not in storage.root().keys():
                    continue  # Older runs did not store motion limits.
                if not group.isMap() or sorted(group.keys()) != sorted(keys.split()):
                    raise ValueError(f"Expected exactly {keys} in workspace in {path}")
            pose[section] = {}
            for key in keys.split():
                node = group.getNode(key)
                if (not (node.isInt() or node.isReal()) or not isfinite(node.real())
                        or (section == "workspace" and node.real() <= 0)):
                    raise ValueError(f"Missing or invalid {section}.{key} in {path}")
                pose[section][key] = node.real()
        return pose
    finally:
        storage.release()


def number(value):
    if value is None:
        raise ValueError("Missing numeric value")
    n = float(value)
    if not isfinite(n):
        raise ValueError(f"Nonfinite measurement {value}")
    return n


def measurement(row):
    xyz = [row[key] for key in ("x_m", "y_m", "z_m")]
    flags = {"1": True, "0": False, "": None}
    # The original tracker labelled visual separation alone as flight.
    state = {"flight": "separated", "acquire": "acquiring"}.get(row["state"], row["state"])
    return dict(state=state,
                track_id=int(row["track_id"]) if row["track_id"] else None,
                at_hand=flags[row["at_hand"]], source=row["source"],
                xyz=list(map(number, xyz)) if any(xyz) else None, in_view=flags[row["in_view"]])


def recover_camera(data, camera):
    """Pinhole intrinsics from the recorded pixel and XYZ of the same centres."""
    rays, pixels = [], []
    for row in csv.DictReader(StringIO(data.decode("utf-8-sig"))):
        if row.get("x_m") and row.get("ball_u"):
            x, y, z = (np.array([float(row[key]) for key in ("x_m", "y_m", "z_m")])-camera[:3, 3]) @ camera[:3, :3]
            rays.append((x/z, y/z))
            pixels.append((float(row["ball_u"]), float(row["ball_v"])))
    if len(rays) < 50:
        raise ValueError("Too few measured centres to recover the camera")
    rays, pixels = np.array(rays), np.array(pixels)
    (fx, cx), (fy, cy) = (np.polyfit(rays[:, i], pixels[:, i], 1) for i in (0, 1))
    if np.percentile(np.abs(rays*(fx, fy)+(cx, cy)-pixels), 95) > 1.:
        raise ValueError("The camera moved in this recording. --contact-fit needs a stationary one")
    size = min(((1280, 720), (848, 480), (640, 480)), key=lambda s: abs(s[0]-2*cx))
    return (fx, fy, cx, cy), size


def exposure(row, camera):
    """Tracked box and camera of one recorded exposure, as in the live observer."""
    if camera is None:
        k = tuple(number(row[f"camera_{key}"]) for key in ("fx", "fy", "cx", "cy"))
        camera = k, (int(row["image_w"]), int(row["image_h"]))
    box = None
    if row["ball_u"]:
        u, v, r = (number(row[key]) for key in ("ball_u", "ball_v", "ball_radius_px"))
        box = (u-r, v-r, u+r, v+r)
    return dict(apple=box, k=camera[0], image_size=camera[1])


def arrival_budget(limits, origin, goal, left_ms):
    """Straight-line simulation from rest, including the recorded settling reserve."""
    delta = np.subtract(goal, origin)
    distance = float(np.linalg.norm(delta))
    required = 1000*(limits.move_time(distance) + limits.reserve_s)
    radius = limits.reachable(left_ms*.001)
    # Even a zero-length move cannot meet a deadline shorter than the reserve.
    closer = xz_radius = None
    if left_ms >= 1000*limits.reserve_s:
        closer = max(0., distance-radius)
        # With ready Y fixed, some reach is already spent on the depth change.
        if abs(delta[1]) <= radius:
            xz_radius = float(np.sqrt(radius**2-delta[1]**2))
    return dict(distance_mm=1000*distance, required_ms=required, margin_ms=left_ms-required,
                xz_radius_mm=None if xz_radius is None else 1000*xz_radius,
                closer_mm=None if closer is None else 1000*closer)


def replay(run, out=None, *, current_view=False, release_cue=None, ready_xz_mm=None,
           preview_pad_mm=None, standby_xz_mm=None, no_preview_pad=False, preview_tcp=None,
           contact_fit=None):
    """Read a snapshot, ignoring a final uncommitted line from a running observer."""
    if out is not None and out.exists():
        raise FileExistsError(f"Choose a new output file. Already exists: {out}")
    pose = geometry(run / "pose.yml")
    data, _, tail = (run / "data/decisions.csv").read_bytes().rpartition(b"\n")
    rows = csv.DictReader(StringIO(data.decode("utf-8-sig")), strict=True)
    missing = REQUIRED.difference(rows.fieldnames or [])
    if missing:
        raise ValueError("Expected an RGB decisions.csv. Missing " + ", ".join(sorted(missing)))
    legacy = "prediction_status" not in rows.fieldnames
    # States of an asynchronous run already contain its late hand evidence.
    late_hand = release_cue is None and "replayed" in rows.fieldnames
    recorded_fit = "contact_views" in rows.fieldnames
    if contact_fit is None:
        contact_fit = recorded_fit and release_cue is None
    if release_cue is None:
        release_cue = "release_cue_used" in rows.fieldnames
    if preview_tcp is None:
        preview_tcp = "tcp_only" in rows.fieldnames
    if preview_tcp and (preview_pad_mm is not None or standby_xz_mm is not None):
        raise ValueError("--preview-tcp cannot be combined with --preview-pad-mm or --standby-xz-mm")
    # Keep the recorded camera geometry for the observation bounds in both modes.
    contact = tcp_geometry(pose) if preview_tcp else pose
    if contact_fit:
        predictor = ContactPredictor(contact)
        camera = None if recorded_fit else recover_camera(data, pose["T_base_color"])
    else:
        predictor = (ReplayPredictor if late_hand else PreviewPredictor if release_cue else FlightPredictor)(contact)
    first_row = next(rows, None)
    if first_row is None:
        raise ValueError("No complete RGB observations yet")
    if None in first_row or None in first_row.values():
        raise ValueError(f"Invalid decisions.csv line {rows.line_num}: Incomplete row")
    # Only restore the run's fixed settings, never its computed predictions.
    if no_preview_pad and (preview_pad_mm is not None or standby_xz_mm is not None):
        raise ValueError("--no-preview-pad cannot be combined with pad options")
    if not preview_tcp and not no_preview_pad and preview_pad_mm is None and "preview_pad_mm" in first_row:
        preview_pad_mm = number(first_row["preview_pad_mm"])
        if standby_xz_mm is None:
            standby = [first_row.get(key, "") for key in ("standby_x_mm", "standby_z_mm")]
            if any(standby):
                standby_xz_mm = list(map(number, standby))
    if preview_pad_mm is None and standby_xz_mm is not None:
        raise ValueError("--standby-xz-mm requires --preview-pad-mm")
    pad = preview_pad_mm is not None
    if preview_tcp:
        motion, extra_fields = TCPPreview(pose, predictor), TCP_FIELDS
    elif pad:
        motion, extra_fields = BlockPreview(pose, predictor, preview_pad_mm, standby_xz_mm), BLOCK_FIELDS
    else:
        motion, extra_fields = MotionPreview(pose), ()
    ready = None
    if ready_xz_mm is not None:
        x, z = ready_xz_mm
        ready = np.array([x*.001, motion.tcp[1], z*.001])
        if not motion.table.contains(ready):
            raise ValueError("Hypothetical ready TCP outside recorded workspace")
    release_cues = 0
    confirmations = []
    release_start = None
    reported = False
    contact_id = None
    predictions = StringIO()
    writer = csv.writer(predictions)
    writer.writerow([*OUTPUT, *extra_fields])
    tcp_refinements = 0
    early_frames = 0
    first_early = None
    trace = None
    states, statuses, ids = Counter(), Counter(), Counter()
    reach_statuses, timing_example = Counter(), None
    sim_statuses = Counter()
    processing, ages = [], []
    first = last = active = None
    start = longest = xyz_frames = tracked_xyz = tracked_in_view = 0
    hand_xyz = hand_in_view = 0
    ballistic_start = longest_ballistic = None
    ballistic_frames = projected_outside = 0
    uncertainties = []
    for row in chain((first_row,), rows):
        try:
            if None in row or None in row.values() or not row["state"]:
                raise ValueError("Incomplete row")
            stamp, age, ms = map(number, (row["stamp_s"], row["age_ms"], row["processing_ms"]))
            result = measurement(row)
            if current_view and result["xyz"] is not None:
                result["in_view"] = in_observation(result["xyz"], pose["face"].ravel(),
                                                   pose["normal"].ravel(), RGB_OBSERVATION)
            if last is not None and stamp <= last:
                raise ValueError("Expected increasing exposure times")
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Invalid decisions.csv line {rows.line_num}: {exc}") from exc
        if first is None:
            first = stamp
        last = stamp
        ages.append(age)
        processing.append(ms)
        states[row["state"]] += 1
        xyz_frames += result["xyz"] is not None
        if result["state"] == "held" and result["at_hand"] and result["xyz"] is not None:
            hand_xyz += 1
            hand_in_view += bool(result["in_view"])
        track = result["track_id"]
        if track != active or result["state"] != "separated":
            release_start = None
            first_early = None
            if trace and trace[-1][1] in ("intercepting", "arrived"):
                reason = "track_changed" if track != active else result["state"]
                trace.append((rows.line_num, reason))
            trace = None
        if result["state"] == "separated" and release_start is None:
            release_start = stamp
            reported = contact_fit and contact_id == track
        if track != active:
            active, start = track, stamp
            ballistic_start = None
        if track is not None:
            ids[track] += 1
            longest = max(longest, stamp - start)
            if result["xyz"] is not None:
                tracked_xyz += 1
                tracked_in_view += bool(result["in_view"])
        # The recorded age includes processing. Let the live predictor own the sample window.
        if contact_fit:
            result.update(exposure(row, camera))
        p = predictor.update(stamp, result, age)
        if contact_fit and p["ballistic"]:
            result.update(state="separated", at_hand=False)
            if release_start is None:
                release_start = stamp
                reported = contact_id == track
        release_cues += p.get("release_cue_used", False)
        preview = motion.update(stamp, result, p, age)
        block = preview.get("tcp_preview", preview.get("block", {}))
        tcp_refinements += bool(block.get("tcp_refined"))
        if block.get("early_left_ms") is not None:
            early_frames += 1
            if first_early is None:
                first_early = dict(line=rows.line_num, samples=p["samples"], left_ms=block["early_left_ms"],
                                   decision_ms=(stamp-first)*1000+age,
                                   target_mm=[1000*block[f"early_{axis}_m"] for axis in "xyz"])
        elif p["status"] not in ("confirmed", "confirming") and p["samples"] < 4:
            first_early = None
        sim_statuses[preview["status"]] += 1
        statuses[p["status"]] += 1
        reach_statuses[p["reach_status"]] += 1
        if p["status"] == "confirmed" and timing_example is None:
            timing_example = {key: p.get(key) for key in TIMING_FIELDS}
            timing_example.update(elapsed_s=stamp-first, track_id=track, motion=preview)
        if p["status"] == "confirmed" and not reported and p["contact_s"] is not None:
            # Count the first confirmation per contiguous release. Neither the
            # hypothetical ready TCP nor this retrospective bound feeds the fit.
            reported, contact_id = True, track
            trace = [] if pad or preview_tcp else None
            goal = motion.tcp + (np.asarray(p["target"])-motion.face)
            left = p["time_left_ms"]
            confirmations.append(dict(
                line=rows.line_num, track_id=track, decision_ms=(stamp-first)*1000+age,
                left_ms=left, goal_mm=(1000*goal).tolist(), uncertainty_mm=1000*p["uncertainty_m"],
                from_separation_ms=(p["contact_s"]-release_start)*1000,
                early=first_early, block=block, motion=preview, trace=trace,
                followed=arrival_budget(motion.limits, preview["tcp"], goal, left),
                ready=None if ready is None else arrival_budget(motion.limits, ready, goal, left)))
        if trace is not None and (not trace or trace[-1][1] != preview["status"]):
            trace.append((rows.line_num, preview["status"]))
            if preview["status"] not in ("intercepting", "arrived", "too_late"):
                trace = None
        ballistic = bool(p.get("ballistic", False))
        if ballistic:
            ballistic_frames += 1
            projected_outside += p.get("inside_tcp") is False
            if p["uncertainty_m"] is not None:
                uncertainties.append(p["uncertainty_m"]*1000)
            if ballistic_start is None:
                ballistic_start = stamp
            if longest_ballistic is None or stamp - ballistic_start > longest_ballistic[0]:
                longest_ballistic = stamp - ballistic_start, ballistic_start - first, stamp - first
        else:
            ballistic_start = None
        if out is not None:
            target = p["target"] if p["target"] is not None else (None,) * 3
            inside = p.get("inside_tcp")
            sim = motion_values(preview)
            writer.writerow((row["stamp_s"], track, row["state"], p["status"], p["samples"],
                             p["stable"], int(ballistic), int(inside) if inside is not None else None,
                             *target, p["remaining_ms"], p["contact_s"],
                             p["rms_m"], p["uncertainty_m"],
                             *(p.get("velocity") or (None,)*3), p.get("az_mps2"),
                             *(p.get(key) for key in TIMING_FIELDS), *(sim[key] for key in MOTION_FIELDS),
                             *(block[key] for key in extra_fields)))
    if out is not None:
        with out.open("x", encoding="utf-8", newline="") as f:
            f.write(predictions.getvalue())
    return dict(frames=len(ages), fps=(len(ages)-1)/(last-first) if last > first else 0.,
                processing_ms=np.percentile(processing, (50, 95)), age_ms=np.percentile(ages, (50, 95)),
                held=states["held"], hand_xyz=hand_xyz, hand_in_view=hand_in_view,
                id_frames=sum(ids.values()), ids=len(ids), xyz_frames=xyz_frames,
                longest_id_s=longest, tracked_xyz=tracked_xyz, tracked_in_view=tracked_in_view,
                legacy_flight=states["flight"] if legacy else 0, separated=states["separated"],
                recorded_flight=0 if legacy else states["flight"],
                ballistic_frames=ballistic_frames, longest_ballistic_s=longest_ballistic,
                projected_outside=projected_outside,
                uncertainty_mm=(min(uncertainties), max(uncertainties)) if uncertainties else None,
                reach_statuses=reach_statuses, timing_example=timing_example, sim_statuses=sim_statuses,
                release_cue=release_cue, release_cues=release_cues, confirmations=confirmations,
                preview_pad_mm=preview_pad_mm, standby_xz_mm=standby_xz_mm, early_frames=early_frames,
                preview_tcp=preview_tcp, tcp_refinements=tcp_refinements,
                default_limits="workspace" not in pose,
                statuses=statuses, confirmed=statuses["confirmed"], partial_tail=bool(tail))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("run", type=Path, help="step123 directory containing pose.yml and data/decisions.csv")
    parser.add_argument("--out", type=Path, help="write per-frame predictions to a new CSV")
    parser.add_argument("--current-view", action="store_true",
                        help="recheck stored XYZ with the current RGB observation bounds")
    parser.add_argument("--release-cue", action=argparse.BooleanOptionalAction,
                        help="use the first off-wrist sample after separation (default follows log format)")
    parser.add_argument("--ready-xz-mm", nargs=2, type=float, metavar=("X", "Z"),
                        help="also compare a fixed virtual ready TCP in base mm, Y at the recorded TCP")
    pad = parser.add_mutually_exclusive_group()
    pad.add_argument("--preview-pad-mm", type=float,
                     help="override recorded pad settings with this radius in mm and hand following "
                          "unless --standby-xz-mm is also specified")
    pad.add_argument("--no-preview-pad", action="store_true", help="use centre tracking even on a pad log")
    parser.add_argument("--standby-xz-mm", nargs=2, type=float, metavar=("X", "Z"),
                        help="move the simulated TCP toward this X/Z during HELD in pad mode")
    parser.add_argument("--preview-tcp", action=argparse.BooleanOptionalAction,
                        help="simulate TCP X/Z only with fixed Y and orientation (default follows log format)")
    parser.add_argument("--contact-fit", action=argparse.BooleanOptionalAction,
                        help="estimate contact from free fall as in --observe --contact-fit "
                             "(default follows log format)")
    args = parser.parse_args()
    try:
        s = replay(args.run, args.out, current_view=args.current_view,
                   release_cue=args.release_cue, ready_xz_mm=args.ready_xz_mm,
                   preview_pad_mm=args.preview_pad_mm, standby_xz_mm=args.standby_xz_mm,
                   no_preview_pad=args.no_preview_pad, preview_tcp=args.preview_tcp,
                   contact_fit=args.contact_fit)
    except (OSError, ValueError, csv.Error, cv2.error) as exc:
        parser.error(str(exc))
    if s["partial_tail"]:
        print("Skipped the final unterminated CSV line.")
    print(f"Replay | {s['frames']} frames at {s['fps']:.2f} FPS")
    print(f"Release cue {'on' if s['release_cue'] else 'off'} | {s['release_cues']} samples reused")
    print("Recorded p50/p95 (ms) | processing %.1f/%.1f  exposure to decision %.1f/%.1f"
          % (*s["processing_ms"], *s["age_ms"]))
    print(f"Frames | held {s['held']}  XYZ {s['xyz_frames']}  ID {s['id_frames']} "
          f"({s['ids']} IDs, longest continuous ID {s['longest_id_s']:.3f} s)")
    print(f"Tracked frames | XYZ {s['tracked_xyz']}  in observation area {s['tracked_in_view']}")
    print(f"Held at wrist ({'current' if args.current_view else 'recorded'} view) | "
          f"{s['hand_in_view']}/{s['hand_xyz']} measured centres inside observation area")
    print(f"Recorded states | legacy separation cue {s['legacy_flight']}  "
          f"separated {s['separated']}  fitted flight {s['recorded_flight']}")
    segment = s["longest_ballistic_s"]
    longest = "none" if segment is None else "%.3f s (%.3f to %.3f s from first exposure)" % segment
    print(f"Ballistic fit | {s['ballistic_frames']} frames  longest segment {longest}")
    if s["uncertainty_mm"]:
        low, high = s["uncertainty_mm"]
        print(f"Projected outside TCP {s['projected_outside']} frames | "
              f"estimated uncertainty {low:.1f} to {high:.1f} mm")
    print("STEP 5 predictions |", "  ".join(f"{k} {v}" for k, v in s["statuses"].most_common()))
    print(f"Confirmed prediction frames {s['confirmed']} | No ground truth in this replay.")
    if s["default_limits"]:
        print("No travel limits in pose.yml. Using default simulation limits.")
    print("STEP 6 simulated timing |", "  ".join(f"{k} {v}" for k, v in s["reach_statuses"].most_common()))
    example = s["timing_example"]
    if example:
        print(f"First confirmed exposure at {example['elapsed_s']:.3f} s | from start {example['reach_status']} | "
              f"{1000*example['move_m']:.1f} mm move  {1000*example['reachable_m']:.1f} mm reachable  "
              f"{example['required_ms']:.1f} ms required including reserve  {example['time_left_ms']:.1f} ms left")
    print("STEP 7 simulated TCP motion |", "  ".join(f"{k} {v}" for k, v in s["sim_statuses"].most_common()))
    if s["preview_tcp"]:
        print(f"SIM TCP only | X/Z motion, fixed Y and orientation | {s['early_frames']} early frames "
              f"(diagnostics only) | {s['tcp_refinements']} path refinements")
    if s["preview_pad_mm"] is not None:
        held = f"standby X/Z {s['standby_xz_mm']} mm" if s["standby_xz_mm"] else "follow hand"
        print(f"SIM block | pad radius {s['preview_pad_mm']:g} mm | HELD {held} | "
              f"{s['early_frames']} early frames (diagnostics only)")
    if example and example["motion"]["required_ms"] is not None:
        m = example["motion"]
        print(f"At first confirmation | from simulated TCP {m['status']} | "
              f"{m['required_ms']:.1f} ms required including reserve  {m['time_left_ms']:.1f} ms left")
    for event in s["confirmations"]:
        print(f"SIM first confirmation | ID {event['track_id']} line {event['line']} | "
              f"decision +{event['decision_ms']:.1f} ms | {event['left_ms']:.1f} ms left | "
              f"TCP goal {np.round(event['goal_mm'], 1)} mm | uncertainty {event['uncertainty_mm']:.1f} mm")
        print(f"  Retrospective time from first separation exposure to predicted contact "
              f"{event['from_separation_ms']:.1f} ms")
        early, block = event["early"], event["block"]
        if early:
            print(f"  Early estimate | line {early['line']} | {early['samples']} samples | "
                  f"{event['decision_ms']-early['decision_ms']:.1f} ms before confirmation | "
                  f"contact {np.round(early['target_mm'], 1)} mm | {early['left_ms']:.1f} ms left")
        if block.get("block_move_m") is not None:
            print(f"  Pad {event['motion']['status']} | usable radius {1000*block['usable_radius_m']:.1f} mm | "
                  f"{1000*block['block_move_m']:.1f} mm in {event['motion']['required_ms']:.1f} ms | "
                  f"margin {block['block_margin_ms']:+.1f} ms")
        if event["trace"]:
            mode = "TCP" if s["preview_tcp"] else "Pad"
            print(f"  {mode} simulation only | " + " -> ".join(f"line {n} {state}" for n, state in event["trace"]))
        origin = "Simulated TCP to centre" if s["preview_pad_mm"] is not None else "Simulated TCP"
        for label, budget in ((origin, event["followed"]),
                              (f"Fixed X/Z {args.ready_xz_mm} mm", event["ready"])):
            if budget is None:
                continue
            if budget["closer_mm"] is None:
                detail = "reserve exceeds time left"
            elif budget["xz_radius_mm"] is None:
                detail = "no feasible X/Z at this ready Y"
            else:
                detail = (f"minimum 3D distance reduction {budget['closer_mm']:.1f} mm | "
                          f"ready X/Z radius {budget['xz_radius_mm']:.1f} mm")
            print(f"  {label} | {budget['distance_mm']:.1f} mm in {budget['required_ms']:.1f} ms | "
                  f"margin {budget['margin_ms']:+.1f} ms | {detail}")
    if args.out:
        print(f"Predictions written to {args.out}")


if __name__ == "__main__":
    main()
