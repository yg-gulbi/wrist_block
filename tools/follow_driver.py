"""Private Doosan service client for explicitly enabled, bounded held-apple steps.

The caller owns the motion interlocks and the node. This client never changes
controller modes or retries commands. A MoveLine acknowledgement is not arrival.
"""

from time import monotonic, sleep

import numpy as np

from calibrate import numeric, tcp_pose
from prepare import rotation_error
from tcp_timing import BlockProfile


SPEED_MM_S, ACCEL_MM_S2 = 20., 100.
BLOCK_SPEED_MM_S, BLOCK_ACCEL_MM_S2 = 50., 250.
CALL_TIMEOUT_S = .060
STOP_TIMEOUT_S = .8
PREFIX = "/dsr01/dsr_controller2/"
ENDPOINTS = {
    "MoveStop": "motion/move_stop",
    "CheckMotion": "motion/check_motion",
    "GetRobotState": "system/get_robot_state",
    "GetRobotMode": "system/get_robot_mode",
    "GetCurrentTcp": "tcp/get_current_tcp",
    "GetCurrentPosj": "aux_control/get_current_posj",
    "GetCurrentPosx": "aux_control/get_current_posx",
    "Fkin": "motion/fkin",
    "Ikin": "motion/ikin",
    "MoveLine": "motion/move_line",
}
NO_TIME = -10000.  # servol: follow the limits, no arrival time (value from the CDRFLEx.servol example).


class FollowDriver:
    stop_call_s = CALL_TIMEOUT_S   # Reply time of MoveStop itself. Test tools allow more.

    def __init__(self, node, *, read_only=False, stream=False):
        import dsr_msgs2.srv as srv
        from rclpy.executors import SingleThreadedExecutor

        self.node = node
        self.clients = {}
        for key, suffix in ENDPOINTS.items():
            if read_only and key in ("MoveLine", "MoveStop"):
                continue
            service = getattr(srv, key)
            self.clients[key] = (service, node.create_client(service, PREFIX+suffix))
        # Discover *all* endpoints before the first move. Never wait for
        # discovery while a command might be in progress.
        for key, (_, client) in self.clients.items():
            if not client.wait_for_service(timeout_sec=2.):
                raise RuntimeError(f"Missing follow service {ENDPOINTS[key]}")
        self.streamer = None
        if stream:
            from dsr_msgs2.msg import ServolStream
            self.message = ServolStream
            self.streamer = node.create_publisher(ServolStream, PREFIX+"servol_stream", 1)
            deadline = monotonic()+2.
            while self.streamer.get_subscription_count() == 0:
                if monotonic() > deadline:
                    raise RuntimeError("The robot driver does not listen to servol_stream")
                sleep(.05)
        self.executor = SingleThreadedExecutor(context=node.context)
        self.executor.add_node(node)

    def close(self):
        if self.executor is not None:
            self.executor.remove_node(self.node)
            self.executor.shutdown(timeout_sec=CALL_TIMEOUT_S)
            self.executor = None

    def _call(self, key, *, reply_s=None, **fields):
        service, client = self.clients[key]
        if self.executor is None or not client.service_is_ready():
            raise RuntimeError(f"Unavailable follow service {ENDPOINTS[key]}")
        request = service.Request(**fields)
        deadline = monotonic() + (CALL_TIMEOUT_S if reply_s is None else reply_s)
        future = client.call_async(request)
        self.executor.spin_until_future_complete(future, timeout_sec=max(0., deadline-monotonic()))
        if not future.done() or future.cancelled() or monotonic() > deadline:
            # This only releases local bookkeeping. A sent move may still execute.
            client.remove_pending_request(future)
            raise RuntimeError(f"{key} timed out or cancelled. Controller state unknown.")
        response = future.result()
        if response is None or not response.success:
            raise RuntimeError(f"{key} failed")
        return response

    def idle(self):
        status = self._call("CheckMotion").status
        if status not in (0, 1, 2):
            raise RuntimeError(f"Unexpected CheckMotion status {status}")
        return status == 0

    def _standby(self):
        return self.idle() and self._call("GetRobotState").robot_state == 1

    def _joints(self):
        return np.deg2rad(numeric(self._call("GetCurrentPosj").pos, (6,), "joint angles"))

    def fk(self, q_rad):
        q = numeric(q_rad, (6,), "joint angles")
        result = self._call("Fkin", pos=np.rad2deg(q).tolist(), ref=0)
        return tcp_pose(result.conv_posx)

    def ready(self):
        """Check active tool, mode and motion state immediately before a step."""
        if self._call("GetRobotMode").robot_mode != 1:
            raise RuntimeError("Expected autonomous mode")
        if self._call("GetCurrentTcp").info != "GripperDA_v1":
            raise RuntimeError("Expected active TCP GripperDA_v1")
        return self._standby()

    def snapshot(self):
        """Return radians, active TCP in base mm and ZYZ degrees, and IK branch."""
        if not self.ready():
            raise RuntimeError("Controller must be idle and in standby")
        q = self._joints()
        info = self._call("GetCurrentPosx", ref=0).task_pos_info
        if len(info) != 1:
            raise RuntimeError("Expected one current TCP and solution")
        data = numeric(info[0].data, (7,), "TCP and solution")
        if data[6] not in range(8):
            raise RuntimeError("Invalid controller IK solution")
        posx = data[:6]
        actual, fk = tcp_pose(posx), self.fk(q)
        if (np.linalg.norm(actual[:3, 3]-fk[:3, 3]) > .001
                or rotation_error(actual, fk) > .1):
            raise RuntimeError("Current TCP and controller FK disagree")
        if not self._standby():
            raise RuntimeError("Controller moved during snapshot")
        return q, posx, int(data[6])

    def ik(self, posx, solution):
        if isinstance(solution, bool) or not isinstance(solution, (int, np.integer)) or solution not in range(8):
            raise ValueError("Expected IK solution 0..7")
        pose = numeric(posx, (6,), "target TCP")
        reply = self._call("Ikin", pos=pose.tolist(), sol_space=int(solution), ref=0)
        return np.deg2rad(numeric(reply.conv_posj, (6,), "controller IK"))

    def move(self, posx, *, block=False, profile=None):
        """Submit one already checked absolute base-frame segment, without blending."""
        if "MoveLine" not in self.clients:
            raise RuntimeError("Read-only follow service")
        pose = numeric(posx, (6,), "target TCP")
        for key in ("MoveStop", "CheckMotion", "GetRobotState", "GetCurrentPosj"):
            if not self.clients[key][1].service_is_ready():
                raise RuntimeError(f"Missing stop or feedback service {ENDPOINTS[key]}")
        speed, accel = ((BLOCK_SPEED_MM_S, BLOCK_ACCEL_MM_S2) if block is True
                        else (SPEED_MM_S, ACCEL_MM_S2))
        if profile is not None:
            if (block is not True or not isinstance(profile, BlockProfile)
                    or not 0. < profile.speed_mm_s <= BLOCK_SPEED_MM_S
                    or not 0. < profile.accel_mm_s2 <= BLOCK_ACCEL_MM_S2
                    or not 0. < profile.duration_s <= 1.):
                raise ValueError("Invalid TCP block profile")
            speed, accel = profile.speed_mm_s, profile.accel_mm_s2
        self._call("MoveLine", pos=pose.tolist(), vel=[speed, 5.],
                   acc=[accel, 20.], time=0., radius=0., ref=0, mode=0,
                   blend_type=0, sync_type=1)

    def streaming(self):
        """True while an accepted velocity stream may be running."""
        return self._call("GetRobotState").robot_state in (1, 2)

    def settled(self):
        """After a velocity stream ended, confirm standby and still joints (rad).

        MoveStop is the last resort only: during speedl motion it can hang.
        """
        deadline = monotonic()+STOP_TIMEOUT_S
        previous, error = None, "still moving"
        sleep(.12)  # controller speedl timeout
        while monotonic() < deadline:
            try:
                if self._standby():
                    q = self._joints()
                    if previous is not None and np.max(np.abs(q-previous)) <= np.deg2rad(.01):
                        return q
                    previous = q
                else:
                    previous = None
            except RuntimeError as exc:
                previous, error = None, exc
            sleep(.04)
        self.stop()
        raise RuntimeError(f"Velocity stream needed MoveStop. {error}")

    def stream(self, posx, speed_mm_s, accel_mm_s2):
        """Replace the servol goal. No reply, and check_motion does not follow it: verify with measured joints."""
        if self.streamer is None:
            raise RuntimeError("Goal streaming not enabled")
        pose = numeric(posx, (6,), "target TCP")
        self.streamer.publish(self.message(pos=pose.tolist(), vel=[float(speed_mm_s), 5.],
                                           acc=[float(accel_mm_s2), 20.], time=NO_TIME))

    def stop(self):
        """Issue one quick stop. Confirm idle, standby and two stable joint samples."""
        if "MoveStop" not in self.clients:
            raise RuntimeError("Read-only follow service")
        deadline = monotonic()+STOP_TIMEOUT_S
        try:
            self._call("MoveStop", reply_s=self.stop_call_s, stop_mode=1)
            previous = None
            while monotonic() < deadline:
                if self._standby():
                    q = self._joints()
                    if (previous is not None and np.max(np.abs(q-previous)) <= np.deg2rad(.01)
                            and monotonic() < deadline):
                        return
                    previous = q
                else:
                    previous = None
                sleep(.04)
        except Exception as exc:
            raise RuntimeError(f"STOP UNCONFIRMED. Controller state unknown. {exc}") from exc
        raise RuntimeError("STOP UNCONFIRMED. Controller did not confirm stationary standby in time.")
