"""I1/I2 offline checks from synthetic depth frames through the exported pad plan."""

import argparse
import csv
import json
from pathlib import Path
import shlex
import subprocess
import sys
import traceback

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MULTI_SEED = ("center", "offset")
APPROACH = MULTI_SEED + ("release",)
HOLD = ("outside", "recede", "late", "miss", "ambiguous", "empty", "still", "carry", "distant")
MOTION_STATES = {"release": "waiting_motion", "still": "waiting_motion",
                 "carry": "non_ballistic", "distant": "outside_view"}
FIELDS = ("test", "case", "seed", "pass", "decision", "previews", "position_error_mm",
          "time_error_ms", "pad_error_mm", "processing_p50_ms", "processing_p95_ms",
          "processing_p99_ms", "processing_max_ms", "frames", "detail")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def run(command, log):
    args = list(map(str, command))
    print("$", shlex.join(args), file=log, flush=True)
    subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=60)


def check_plan(path, preview, truth, result):
    """Evaluate the *exported* motion at actual first contact, independently of the fit."""
    target = np.array([float(preview["target_" + axis]) for axis in "xyz"])
    forecast = float(preview["contact_s"])
    actual = float(truth["contact_s"])
    point = np.array(truth["target_m"])
    result["position_error_mm"] = 1000 * np.linalg.norm(target - point)
    result["time_error_ms"] = 1000 * abs(forecast - actual)

    rows = read_rows(path)
    require(len(rows) >= 2, "missing plan samples")
    t = np.array([float(row["stamp_s"]) for row in rows])
    pad = np.array([[float(row[axis + "_m"]) for axis in "xyz"] for row in rows])
    require(np.isfinite(t).all() and np.isfinite(pad).all(), "nonfinite plan")
    require(float(preview["stamp_s"]) - 1e-6 <= t[0] <= actual, "bad plan start")
    dt = np.diff(t)
    require(np.all(np.abs(dt[:-1] - .010) <= 2e-6) and 0 < dt[-1] <= .010002,
            "expected a 100 Hz grid with an optional fractional final step")
    require(abs(t[-1] - forecast) <= 1e-6, "last row must be at forecast contact")
    require(np.linalg.norm(pad[0] - [.70, 0, .40]) <= 1e-5, "wrong initial pad centre")
    require(np.all(np.linalg.norm(pad[-2:] - target, axis=1) <= 1e-5),
            "pad must arrive before forecast contact and hold")
    require(np.all(np.abs(pad[:, 0] - .70) <= 1e-5), "pad leaves the contact plane")
    if truth["case"] in ("offset", "release"):
        require(np.linalg.norm(pad[0] - point) > .060, "offset must miss an unmoving pad")
    if truth["case"] == "release":
        require(float(preview["stamp_s"]) >= truth["release_s"] + .100 - 1e-6,
                "preview before 100 ms of free flight")
    # If the ball arrives after the forecast, the pad keeps waiting at the final pose.
    at_contact = np.array([np.interp(actual, t, column) for column in pad.T])
    result["pad_error_mm"] = 1000 * np.linalg.norm(at_contact - point)
    require(result["position_error_mm"] <= 30, "contact point error exceeds 30 mm")
    require(result["time_error_ms"] <= 10, "contact time error exceeds 10 ms")
    require(result["pad_error_mm"] <= 60, "actual contact outside the 60 mm radius pad")


def check_motion(decisions, truth):
    """Require a visible ball so missed detections cannot pass a motion check."""
    case = truth["case"]
    if case == "release":
        require(abs(truth["release_s"] - .30) < 1e-6 and abs(truth["contact_s"] - .90) < 1e-6,
                "expected 300 ms at rest followed by a 600 ms flight")
        decisions = [r for r in decisions if float(r["stamp_s"]) < truth["release_s"]]
    visible = [r for r in decisions if r["count"] == "1"]
    t = np.array([float(r["stamp_s"]) for r in visible])
    require(len(t) >= 10 and t[-1] - t[0] >= .100 - 1e-6, "insufficient single-ball detections")
    xyz = np.array([[float(r[a + "_m"]) for a in "xyz"] for r in visible])
    if case in ("still", "release"):
        require(np.max(np.linalg.norm(xyz - xyz[0], axis=1)) < .005,
                "held ball did not stay in place")
    elif case == "carry":
        # Straight approach to first contact at x=0.730 m, t=0.600 s.
        expected = np.column_stack((.730 + 1.2 * (.600 - t), np.zeros_like(t), np.full_like(t, .4)))
        require(np.max(np.linalg.norm(xyz - expected, axis=1)) < .005,
                "carried ball did not approach the pad at constant velocity")
    elif case == "distant":
        require(np.all(xyz[:, 0] - .700 - .030 > 1.8), "distant ball entered observation range")
    expected_state = MOTION_STATES[case]
    require(any(r["state"] == expected_state for r in visible), f"missing {expected_state} state")


def evaluate(folder, result, timings):
    source, output = folder / "input", folder / "output"
    frames = read_rows(source / "frames.csv")
    decisions = read_rows(output / "decisions.csv")
    result["frames"] = len(decisions)
    require(len(decisions) == len(frames) > 0, "expected one decision per frame")
    for frame, row in zip(frames, decisions):
        require(abs(float(frame["stamp_s"]) - float(row["stamp_s"])) <= 1e-6,
                "decision stamp does not match exposure")
    states = [row["state"] for row in decisions]
    count = states.count("preview")
    result["previews"] = count
    # A later empty frame must not conceal an earlier explicit rejection.
    result["decision"] = next((s for s in ("preview", "late", "outside", "no_intercept",
                                           "ambiguous", "non_ballistic", "outside_view",
                                           "waiting_motion") if s in states), states[-1])
    samples = [float(r["processing_ms"]) for r in decisions if r["state"] != "finished"]
    require(samples and np.isfinite(samples).all() and min(samples) >= 0, "invalid timing")
    for pct in (50, 95, 99):
        result[f"processing_p{pct}_ms"] = np.percentile(samples, pct)
    result["processing_max_ms"] = max(samples)
    timings.extend(samples)
    plan = output / "plan.csv"
    truth = json.loads((source / "truth.json").read_text(encoding="utf-8"))
    if truth["case"] in MOTION_STATES:
        check_motion(decisions, truth)
    if result["test"] == "I2":
        require(count == 0 and "finished" not in states and not plan.exists(),
                "a rejected case produced a plan")
        return
    require(count == 1, "expected exactly one preview")
    index = states.index("preview")
    require("finished" not in states[:index] and all(s == "finished" for s in states[index+1:]),
            "unexpected state before or after preview")
    check_plan(plan, decisions[index], truth, result)


def check_case(exe, out, case, seed, timings):
    folder = out / f"{case}_{seed}"
    folder.mkdir()
    result = {"case": case, "seed": seed, "test": "I1" if case in APPROACH else "I2",
              "pass": False, "detail": ""}
    with (folder / "run.log").open("w", encoding="utf-8") as log:
        try:
            run([sys.executable, ROOT / "tools/simulate.py", folder / "input",
                 "--case", case, "--seed", seed], log)
            run([exe, folder / "input", ROOT / "config/demo_camera.yml",
                 ROOT / "config/demo.yml", folder / "output"], log)
            evaluate(folder, result, timings)
            result["pass"] = True
        except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as exc:
            traceback.print_exc(file=log)
            result["detail"] = str(exc)
        print(json.dumps(result, ensure_ascii=False), file=log)
    return result


def report(results, timings):
    lines = ["손목 카메라 합성 깊이 영상 시험 결과"]
    for test in ("I1", "I2"):
        rows = [r for r in results if r["test"] == test]
        lines.append(f"{test} 통과 {sum(r['pass'] for r in rows)}/{len(rows)}")
    for key, label, unit in (("position_error_mm", "접촉점", "mm"),
                             ("time_error_ms", "접촉 시각", "ms"),
                             ("pad_error_mm", "실제 모의 접촉 시 패드 중심 거리", "mm")):
        values = [r[key] for r in results if key in r]
        if values:
            lines.append(f"{label} 최대 편차 {max(values):.3f} {unit} ({len(values)}건)")
    if timings:
        p50, p95, p99 = np.percentile(timings, [50, 95, 99])
        lines.append(f"finished 제외 {len(timings)}프레임 처리 시간(ms) "
                     f"p50 {p50:.3f}, p95 {p95:.3f}, p99 {p99:.3f}, 최대 {max(timings):.3f}")
    lines.append("카메라 수집, 통신, 실제 팔 동작 지연과 타격 결과는 측정하지 않았습니다.")
    for r in results:
        if not r["pass"]:
            lines.append(f"실패 {r['case']}_{r['seed']}  {r['detail']}")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--exe", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    exe, out = args.exe.resolve(), args.out.resolve()
    if not exe.is_file():
        parser.error(f"missing executable {exe}")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        parser.error(f"expected a fresh output directory at {out}")
    out.mkdir(parents=True, exist_ok=True)
    results, timings = [], []
    with (out / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        for case in APPROACH + HOLD:
            for seed in (range(7, 12) if case in MULTI_SEED else (7,)):
                row = check_case(exe, out, case, seed, timings)
                results.append(row)
                writer.writerow(row)
                stream.flush()
                print(f"{case}_{seed}  {'PASS' if row['pass'] else 'FAIL'}  "
                      f"{row.get('decision', '')} {row['detail']}", flush=True)
    text = report(results, timings)
    (out / "results.txt").write_text(text, encoding="utf-8")
    print(text, end="")
    return 0 if all(r["pass"] for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
