"""Raise the tool vertically, travel level to above HOME, then finish at HOME.

For stops outside the normal TCP table, where the direct joint return is refused.
Only TCP and joint samples are checked. Held objects and obstacles are unknown.
"""

import csv
from dataclasses import replace
import time

import numpy as np

import prepare
import start_y as base


# Travel height of the TCP in base. A higher start keeps its height. At X 651 mm the
# arm is almost straight from 190 mm upwards, so a higher lift is not reachable there.
LIFT_Z_MM = 150.
X_LIMIT_MM = 700.  # Only for leaving the table edge. The final joint move uses the normal table.
LINE_SPEED, LINE_ACCEL = [50., 10.], [100., 20.]  # mm and deg
STEP_MM, MAX_STEP_DEG = 10., 8.  # at most 40 deg/s at the line speed
FIELDS = ["segment", *base.PATH_FIELDS]


class LiftController(base.Controller):
    READ_ENDPOINTS = base.Controller.READ_ENDPOINTS | {"motion/ikin", "aux_control/get_current_posx"}
    MOTION_ENDPOINTS = base.Controller.MOTION_ENDPOINTS | {"motion/move_line"}

    def posx(self):
        info = self.request("aux_control/get_current_posx", self.services.GetCurrentPosx, ref=0).task_pos_info
        if len(info) != 1:
            raise RuntimeError("Expected one current TCP and solution")
        data = prepare.numeric(info[0].data, (7,), "TCP and solution")
        return data[:6], int(data[6])

    def ik(self, pose, solution):
        reply = self.request("motion/ikin", self.services.Ikin, pos=pose.tolist(),
                             sol_space=solution, ref=0)
        return prepare.numeric(reply.conv_posj, (6,), "controller IK")

    def line(self, pose):
        self.request("motion/move_line", self.services.MoveLine, timeout=45., pos=pose.tolist(),
                     vel=LINE_SPEED, acc=LINE_ACCEL, time=0., radius=0., ref=0, mode=0,
                     blend_type=0, sync_type=0)


def plan(robot, arm, table, start):
    """Return the line targets, all samples and the predicted joints above HOME."""
    pose, solution = robot.posx()
    if robot.fk(start)[2, 2] > -.98:
        raise ValueError("Lift-home needs the tool pointing down")
    home = robot.fk(base.HOME)[:3, 3] * 1000
    up, across = pose.copy(), pose.copy()
    up[2] = across[2] = max(pose[2], LIFT_Z_MM)
    across[:2] = home[:2]
    wide = replace(table, x_max_m=max(table.x_max_m, X_LIMIT_MM * .001))
    lines, rows, q = [], [], start
    previous = pose
    for name, goal in (("lift", up), ("across", across)):
        distance = np.linalg.norm(goal[:3] - previous[:3])
        if distance < 1.:
            continue
        for part in np.linspace(0., 1., int(np.ceil(distance / STEP_MM)) + 1):
            wanted = previous + part * (goal - previous)
            joints = robot.ik(wanted, solution)
            if np.max(np.abs(joints - q)) > MAX_STEP_DEG:
                raise ValueError(f"Joint jump on the {name} line at {wanted[:3].round(1)} mm")
            tcp = base.checked_tcp(arm, wide, joints, robot.fk)
            if np.linalg.norm(tcp[:3, 3] * 1000 - wanted[:3]) > 1.:
                raise ValueError(f"Controller IK and FK disagree on the {name} line")
            rows.append([name, *joints, *(tcp[:3, 3] * 1000), *tcp[:3, 2]])
            q = joints
        lines.append((name, goal))
        previous = goal
    last = base.home_path(robot, arm, table, q)
    rows += [["home", *row] for row in last]
    return lines, rows, q


def go_home(robot, arm, table, out, move):
    """Reach HOME from anywhere. A tool pointing down is raised before it travels."""
    start = robot.stationary()
    if not base.close_to(start, base.HOME) and robot.fk(start)[2, 2] < -.98:
        lift_home(robot, arm, table, out, move)
    else:
        base.home_stage(robot, arm, table, out, move)


def lift_home(robot, arm, table, out, move):
    start = robot.stationary()
    if base.close_to(start, base.HOME):
        print("Already at manual home. No move requested.")
        return
    lines, rows, above = plan(robot, arm, table, start)
    with (out / "lift_home.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        writer.writerows(rows)
    xyz = np.array([row[7:10] for row in rows], dtype=float)
    for name, goal in lines:
        print(f"LIFT HOME | {name} -> {goal[:3].round(1)} mm")
    print(f"LIFT HOME | home -> {xyz[-1].round(1)} mm, lowest TCP after the start "
          f"{xyz[1:, 2].min():.1f} mm")
    print("TCP and joint samples only. No collision or held-object check.")
    if not move:
        print("Check only. No motion requested. To MOVE home: ./step123.sh --return-home")
        return
    if not base.close_to(robot.stationary(), start):
        raise RuntimeError("Joints changed before move")
    for name, goal in lines:
        print(f"LIFT HOME | moving: {name}", flush=True)
        robot.line(goal)
        time.sleep(.3)
        q = robot.stationary()
        tcp = robot.fk(q)
        base.log_position(out, name, q, tcp)
        if np.linalg.norm(tcp[:3, 3] * 1000 - goal[:3]) > 1.:
            raise RuntimeError(f"Controller did not reach the end of the {name} line. Stopping here")
    q = robot.stationary()
    if np.max(np.abs(q - above)) > 1.:
        raise RuntimeError("Unexpected joints above HOME. Stopping here")
    base.home_path(robot, arm, table, q)
    base.move_once(robot, arm, table, q, q, base.HOME)
    base.log_position(out, "HOME", base.HOME, robot.fk(base.HOME))
    print("Manual home reached.")
