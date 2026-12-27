"""B4 offline comparison of fixed-Y starting points. No robot or motion plans.

One sample per separated track ID per run. The first confirmed prediction is
an estimate, not a measured impact. Assume already at rest at each candidate.
Time margins exclude pre-positioning, controller checks and dispatch delay.
"""

import argparse
from collections import Counter, deque
import csv
from pathlib import Path
import sys

import numpy as np

from live_follow import BLOCK, RADIUS
from rgb_flight import FlightPredictor, MAX_AGE_MS
from rgb_replay import geometry, measurement, number
from tcp_preview import tcp_geometry


def budget(predictor, origin, fit):
    """Time for a hypothetical displacement, with independent geometric checks."""
    if origin is None or fit is None:
        return {}
    target = np.asarray(fit["target"])
    distance = float(np.linalg.norm(target-origin))
    left = fit["remaining_ms"]
    need = 1000*(BLOCK.move_time(distance) + BLOCK.reserve_s)
    local = all(predictor.table.contains(p) and np.linalg.norm(p-predictor.tcp) <= RADIUS
                for p in (origin, target))
    return dict(distance_mm=distance*1000, need_ms=need, margin_ms=left-need,
                local=int(local), within_step=int(distance <= BLOCK.max_travel_m))


def compare(runs):
    """Require non-overlapping chronological runs in the same base frame."""
    history = []
    last = None
    for run in runs:
        predictor = FlightPredictor(tcp_geometry(geometry(run / "pose.yml")))
        tcp = predictor.tcp
        path = run / "data/decisions.csv"
        tracks = {}
        held = deque(maxlen=6)
        active = None
        with (path if path.exists() else run / "decisions.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = csv.DictReader(f, strict=True)
            for row in rows:
                stamp, age = number(row["stamp_s"]), number(row["age_ms"])
                if last is not None and stamp <= last:
                    raise ValueError("Supply complete, non-overlapping runs in chronological order")
                obs = measurement(row)
                tid = obs["track_id"]
                if tid != active or last is None or stamp-last > .100:
                    held.clear()
                active, last = tid, stamp
                fit = predictor.update(stamp, obs, age)
                if tid is None:
                    continue
                if tid not in tracks:
                    # Freeze prior information before seeing this track's first frame.
                    prior = [point for contact, point in history
                             if contact < stamp and abs(point[1]-tcp[1]) <= .001]
                    tracks[tid] = dict(prior=prior, anchor=None, start=None, first=None,
                                       fit=None, statuses=Counter())
                track = tracks[tid]
                if track["fit"] is not None:
                    continue
                if obs["state"] != "separated":
                    if (track["start"] is None and track["anchor"] is None
                            and obs["state"] == "held" and obs["at_hand"] and obs["in_view"]
                            and obs["source"] in ("NanoTrack", "YOLO") and row.get("pose_checked") == "1"
                            and obs["xyz"] and 0 <= age <= MAX_AGE_MS
                            and (obs["xyz"]-tcp) @ predictor.normal >= .50):
                        held.append(obs["xyz"])
                        if len(held) == 6 and np.linalg.norm(np.ptp(held, axis=0)) <= .030:
                            track["anchor"] = np.median(held, axis=0)
                    else:
                        held.clear()
                    continue
                held.clear()
                if track["start"] is None:
                    track["start"] = rows.line_num
                track["statuses"][fit["status"]] += 1
                if fit["status"] == "confirmed":
                    track.update(first=rows.line_num, fit=fit)
                    history.append((fit["contact_s"], fit["target"]))
        if not tracks:
            raise ValueError(f"No tracked RGB observations in {run}")
        for tid, track in tracks.items():
            if track["start"] is None:
                continue
            fit, prior = track["fit"], track["prior"]
            left = fit["remaining_ms"] if fit else None
            sources = dict(current=tcp, held=track["anchor"],
                           past=np.median(prior, axis=0) if prior else None)
            for strategy, point in sources.items():
                origin = None if point is None else np.array([point[0], tcp[1], point[2]])
                yield dict(run=run.name, track=tid, separation_row=track["start"], first_row=track["first"],
                           statuses=" ".join(f"{k}={v}" for k, v in track["statuses"].items()),
                           strategy=strategy, available=int(origin is not None), prior_n=len(prior),
                           left_ms=left, reach_mm=1000*BLOCK.reachable(left*.001) if fit else None,
                           **budget(predictor, origin, fit))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path, help="Oldest first, same base frame and tool")
    rows = list(compare(parser.parse_args().runs))
    fields = ("run track separation_row first_row statuses strategy available prior_n left_ms "
              "reach_mm distance_mm need_ms margin_ms local within_step").split()
    writer = csv.DictWriter(sys.stdout, fields)
    writer.writeheader()
    writer.writerows(rows)
    n = sum(r["first_row"] is not None and r["strategy"] == "current" for r in rows)
    print(f"First confirmations {n}/{len(rows)//3} separated IDs. Blank first_row = unconfirmed. "
          "IDs need not equal throws. HELD uses first stable six XYZ. Past uses earlier predicted "
          "contacts only. Distances assume already waiting. Local and step limits apply even when "
          "margin is positive. No control checks, commands or evidence of impact.", file=sys.stderr)


if __name__ == "__main__":
    main()
