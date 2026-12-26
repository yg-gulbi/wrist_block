"""Replay synthetic ±Y apple throws and verify association, tracking and pad plans."""

import argparse
import csv
from itertools import groupby
import json
from pathlib import Path
import subprocess
import sys
import traceback

import cv2
import numpy as np

from integration import ROOT, read_rows, require, run

sys.path.insert(0, str(ROOT / "tools"))
from fit_drag import fit, load_clip


TRIALS = ("pos_throw", "neg_throw", "pos_no_person", "pos_hold", "pos_carry",
          "pos_lost", "pos_switch_ball", "pos_outside", "pos_no_ball", "pos_drag", "pos_drag_model")
FIELDS = ("trial", "seed", "pass", "fitted_drag_per_s", "previews", "preview_s", "tracking_frames",
          "max_center_error_mm", "position_error_mm", "time_error_ms", "states", "detail")


def xyz(row):
    return np.array([float(row[a + "_m"]) for a in "xyz"])


def check_plan(path, preview, truth, result):
    start = np.array([.380, .230, .550] if truth["side"] == "pos" else [0., -.700, .400])
    target = np.array([float(preview["target_" + a]) for a in "xyz"])
    when, contact = float(preview["stamp_s"]), float(preview["contact_s"])
    result["preview_s"] = when
    result["position_error_mm"] = 1000 * np.linalg.norm(target - truth["target_m"])
    result["time_error_ms"] = 1000 * abs(contact - truth["contact_s"])
    require(when >= truth["release_s"] + .100 - 1e-6, "less than 100 ms of free flight")
    require(result["position_error_mm"] <= 30, "contact point error exceeds 30 mm")
    require(result["time_error_ms"] <= 10, "contact time error exceeds 10 ms")
    tcp = np.array([float(preview["tcp_target_" + a + "_m"]) for a in "xyz"])
    require(np.allclose(tcp, target), "TCP and pad coincide in the synthetic fixture")
    require(0 < np.linalg.norm(target-start) <= float(preview["reachable_m"]),
            "target outside time-limited disk")
    require(0 < float(preview["travel_s"]) <= contact - when - .055 + 1e-6,
            "insufficient travel or settling time")

    rows = read_rows(path)
    require(len(rows) > 2, "missing motion samples")
    t = np.array([float(r["stamp_s"]) for r in rows])
    pad = np.array([xyz(r) for r in rows])
    geometry = cv2.FileStorage(str(path.parents[1] / "geometry.yml"), cv2.FILE_STORAGE_READ)
    table = geometry.getNode("tcp_workspace")
    low = [table.getNode(a + "_min_m").real() for a in "xyz"]
    high = [table.getNode(a + "_max_m").real() for a in "xy"]
    geometry.release()
    require(np.all(pad >= np.array(low)-1e-9) and np.all(pad[:, :2] <= np.array(high)+1e-9),
            "a TCP sample is outside the table or below the permitted height")
    dt = np.diff(t)
    require(abs(t[0] - when) < 1e-6 and abs(t[-1] - contact) < 1e-6
            and np.allclose(dt[:-1], .010) and 0 < dt[-1] <= .010001, "bad plan timing")
    require(np.allclose(pad[0], start) and np.allclose(pad[:, 1], start[1])
            and np.allclose(pad[t >= contact - .055], target), "bad pad start, plane or hold")
    velocity = np.diff(pad, axis=0) / dt[:, None]
    acceleration = 2 * np.diff(velocity, axis=0) / (dt[1:] + dt[:-1])[:, None]
    require(np.max(np.linalg.norm(velocity, axis=1)) <= .45001
            and np.max(np.linalg.norm(acceleration, axis=1)) <= 3.0001, "pad motion exceeds limits")


def evaluate(folder, result):
    source, output = folder / "input", folder / "output"
    truth = json.loads((source / "truth.json").read_text(encoding="utf-8"))
    case = truth["case"]
    positions = read_rows(source / "truth.csv")
    frames = read_rows(source / "frames.csv")
    rows = read_rows(output / "decisions.csv")
    require(len(rows) == len(positions) == len(frames) == 86, "incomplete 90 Hz sequence")
    states = [r["state"] for r in rows]
    phases = [key for key, _ in groupby(states)]
    result.update(states=" ".join(phases), previews=states.count("preview"),
                  tracking_frames=states.count("tracking"))
    errors = []
    for i, (frame, pos, row) in enumerate(zip(frames, positions, rows)):
        require(all(abs(float(r["stamp_s"]) - i / 90) < 1e-6 for r in (frame, pos, row)),
                f"exposure mismatch at frame {i}")
        # The person is needed to establish a hold. A flying apple may later
        # obscure part of the silhouette, but must itself remain tracked.
        if i <= 36 or case in ("no_person", "no_ball", "hold", "carry"):
            require(int(row["person_count"]) == (case != "no_person"), f"person at frame {i}")
        visible = case != "no_ball" and i >= 9 and not (case == "lost" and 41 <= i <= 44)
        require(int(row["count"]) == visible, f"apple count at frame {i}")
        if visible:
            error = 1000 * np.linalg.norm(xyz(row) - xyz(pos))
            require(error <= 5, f"apple centre error {error:.3f} mm at frame {i}")
            errors.append(error)
        require((row["at_hand"] == "1") == (states[i] in ("acquiring", "held")),
                f"inconsistent hand association at frame {i}")
    if errors:
        result["max_center_error_mm"] = max(errors)

    plan = output / "plan.csv"
    expected = result["trial"] in ("pos_throw", "neg_throw", "pos_drag_model")
    require(result["previews"] == int(expected) and plan.exists() == expected,
            "unexpected number of previews or plan files")
    if case in ("no_person", "no_ball"):
        require(phases == ["waiting_person" if case == "no_person" else "waiting_ball"],
                "acquisition without both person and apple")
        return

    require(phases[:3] == ["waiting_ball", "acquiring", "held"]
            and states[9] == "acquiring" and 18 <= states.index("held") <= 36
            and states[36] == "held", "expected stable hand association before release")
    if case in ("hold", "carry"):
        require(len(phases) == 3, "a held apple triggered flight tracking")
        displacement = np.linalg.norm(xyz(rows[-1]) - xyz(rows[36]))
        require(displacement > .4 if case == "carry" else displacement < .005, "bad held motion")
    elif case in ("lost", "switch_ball"):
        require(phases[3:] == ["observing", "track_lost", "waiting_ball"]
                and states[41] == "track_lost", "continued tracking after loss or replacement")
    elif expected:
        require(phases[3:] == ["observing", "confirming", "preview", "tracking"]
                and result["tracking_frames"] >= 10, "incomplete flight tracking")
        check_plan(plan, rows[states.index("preview")], truth, result)
    else:
        require(phases[3:5] == ["observing", "confirming"] and phases[5:] and
                set(phases[5:]) <= {"outside_tcp", "late"}, "expected an unreachable forecast")


def check_tcp_guards(exe, out):
    """Replay identical detections with changed or incomplete workspace measurements."""
    source = out / "pos_throw"
    base = (source / "geometry.yml").read_text().split("tcp_workspace:")[0]
    for name, x_min, z_min, expected in (
            ("missing", None, None, "workspace_unset"),
            ("edge", .330, .020, "outside_tcp"),  # nominal target X = 315 mm
            ("floor", .000, .560, "outside_tcp")):  # start Z = 550 mm
        folder = out / ("guard_" + name)
        folder.mkdir()
        bounds = "" if x_min is None else (
            f"tcp_workspace: {{ x_min_m: {x_min}, x_max_m: 0.580, "
            f"y_min_m: -0.300, y_max_m: 0.300, z_min_m: {z_min} }}\n")
        config = folder / "geometry.yml"
        config.write_text(base + bounds)
        with (folder / "run.log").open("w") as log:
            run([exe, source / "input", ROOT / "config/demo_camera.yml", config, folder / "output"], log)
        rows = read_rows(folder / "output/decisions.csv")
        require(any(row["state"] == expected for row in rows)
                and not (folder / "output/plan.csv").exists(), f"TCP guard failed: {name}")
    print("TCP guards PASS (missing bounds, table edge, Z floor)")


def trial(exe, out, name):
    folder = out / name
    folder.mkdir()
    side, case = name.split("_", 1)
    model = case == "drag_model"
    seed = 8 if model else 7
    result = {"trial": name, "seed": seed, "pass": False, "detail": ""}
    with (folder / "run.log").open("w", encoding="utf-8") as log:
        try:
            config = ROOT / "config" / ("demo_y.yml" if side == "pos" else "demo_neg_y.yml")
            text = config.read_text(encoding="utf-8")
            if model:
                # Calibrate on the previous seed-7 observations only. The
                # independent seed-8 validation clip has not been generated yet.
                calibration = out / "pos_drag/output/decisions.csv"
                k, fitted, gravity = fit([load_clip(calibration)])
                result["fitted_drag_per_s"] = k
                print(f"{calibration}: k={k}, RMS {fitted} m vs {gravity} m", file=log)
                require(abs(k - .65) < .02 and fitted < gravity, "drag fit failed calibration")
                require(text.count("drag_per_s: 0.0") == 1, "expected gravity-only demo defaults")
                text = text.replace("drag_per_s: 0.0", f"drag_per_s: {k:.12g}")
            geometry = folder / "geometry.yml"
            geometry.write_text(text, encoding="utf-8")
            run([sys.executable, "-B", ROOT / "tools/throw_scene.py", folder / "input",
                 "--case", "drag_cross" if model else case, "--side", side, "--seed", seed], log)
            run([exe, folder / "input", ROOT / "config/demo_camera.yml", geometry, folder / "output"], log)
            evaluate(folder, result)
            result["pass"] = True
        except (ValueError, TypeError, KeyError, OSError, subprocess.SubprocessError) as exc:
            traceback.print_exc(file=log)
            result["detail"] = str(exc)
        print(json.dumps(result), file=log)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    exe, out = args.exe.resolve(), args.out.resolve()
    if not exe.is_file():
        parser.error(f"missing executable {exe}")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error(f"expected a fresh output directory at {out}")
    out.mkdir(parents=True, exist_ok=True)
    passed = 0
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for name in TRIALS:
            row = trial(exe, out, name)
            writer.writerow(row)
            stream.flush()
            passed += row["pass"]
            print(f"{name}  {'PASS' if row['pass'] else 'FAIL'}  {row['detail']}", flush=True)
    print(f"모형 사과 합성 시험 통과 {passed}/{len(TRIALS)}")
    if passed == len(TRIALS):
        check_tcp_guards(exe, out)
    return 0 if passed == len(TRIALS) else 1


if __name__ == "__main__":
    sys.exit(main())
