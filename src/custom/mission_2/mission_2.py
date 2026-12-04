"""Mission 2: walk to the front of the cone whose colour the command names.

Robot-relative pipeline (no map pose needed):
  1. target colour from the planner params (natural-language command)
  2. camera RGB-D: HSV segmentation per colour + depth -> 3D cone points
  3. TF camera_color_optical_frame -> pelvis (robot_state_publisher)
  4. goal = target cone centre + 0.75 m along the cone-row normal toward the robot
     (judge box: 0.5 m square centred 0.75 m in front of the cone)
  5. visual servo to the goal; when the cone leaves the view (last ~1 m),
     dead-reckon the goal from the commanded velocity
  6. stop, settle, return. /g1/respawned restarts from step 2 (colours reshuffle).

Debug: export M2_DEBUG_DIR=/tmp/m2 to save annotated camera frames (1 per second).
"""
from __future__ import annotations

import math
import os
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
SRC_ROOT = Path(__file__).resolve().parents[2]
for p in (SRC_ROOT, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from mission_api import Mission, MissionResult, run_standalone  # noqa: E402
from cone_detector import detect_cones, draw_debug, parse_color  # noqa: E402

CAMERA_FRAME = "camera_color_optical_frame"
BASE_FRAME = "pelvis"

STANDOFF = 0.75        # judge: box centre = cone + 0.75 m toward the front
CONE_RADIUS = 0.15     # visible surface -> cone axis (mid-height radius)
GOAL_TOL = 0.08        # stop when the goal is this close [m]
LOST_S = 1.0           # target unseen this long while still far -> search
DR_LIMIT_S = 8.0       # max dead-reckoning time without seeing the target
NEAR_CONE = 1.2        # cone closer than this may be out of view -> trust dead reckoning
LOOP_HZ = 10.0
TIME_LIMIT_S = 150.0
SEARCH_TIMEOUT_S = 25.0

VX_MAX, VX_BACK, VY_MAX, WZ_MAX = 0.35, 0.15, 0.25, 0.5
V_MIN = 0.08           # locomotion dead-band
KP_LIN, KP_YAW = 0.8, 1.2
SEARCH_WZ = 0.35
DR_GAIN = 1.0          # actual / commanded speed (tune on the server)


def quat_to_R(w, x, y, z) -> np.ndarray:
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def propagate(p: np.ndarray, cmd, dt: float) -> np.ndarray:
    """Move a body-frame point by the robot's own motion (vx, vy, wz) over dt."""
    vx, vy, wz = (DR_GAIN * c for c in cmd)
    p = p - np.array([vx, vy]) * dt
    a = -wz * dt
    c, s = math.cos(a), math.sin(a)
    return np.array([c * p[0] - s * p[1], s * p[0] + c * p[1]])


def stamp_s(msg) -> float:
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


class Mission2(Mission):
    MISSION = 2

    def __init__(self) -> None:
        super().__init__()
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import CameraInfo, Image
        from std_msgs.msg import Empty

        self._lock = threading.Lock()
        self._rgb = None          # (stamp, HxWx3 uint8 RGB)
        self._depth = None        # (stamp, HxW float32 m)
        self._K = None
        self._last_frame_stamp = -1.0
        self._respawned = threading.Event()
        self._debug_dir = os.environ.get("M2_DEBUG_DIR")
        self._debug_t = 0.0
        self._target = None

        q = qos_profile_sensor_data
        self.create_subscription(Image, "/camera/color/image_raw", self._on_rgb, q)
        self.create_subscription(Image, "/camera/depth/image_raw", self._on_depth, q)
        self.create_subscription(CameraInfo, "/camera/camera_info", self._on_info, q)
        self.create_subscription(Empty, "/g1/respawned", lambda _m: self._respawned.set(), 10)

    # ---------------- sensor callbacks ----------------
    def _on_rgb(self, msg) -> None:
        if msg.encoding not in ("rgb8", "bgr8"):
            return
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :msg.width * 3]
        img = img.reshape(msg.height, msg.width, 3)
        if msg.encoding == "bgr8":
            img = img[..., ::-1]
        with self._lock:
            self._rgb = (stamp_s(msg), img.copy())

    def _on_depth(self, msg) -> None:
        if msg.encoding != "32FC1":
            return
        d = np.frombuffer(msg.data, np.float32).reshape(msg.height, msg.step // 4)[:, :msg.width]
        with self._lock:
            self._depth = (stamp_s(msg), d.copy())

    def _on_info(self, msg) -> None:
        if self._K is None:
            self._K = np.array(msg.k, dtype=float).reshape(3, 3)

    # ---------------- perception ----------------
    def _cam_to_base(self):
        try:
            from rclpy.time import Time
            tf = self._tf().lookup_transform(BASE_FRAME, CAMERA_FRAME, Time())
        except Exception:
            return None
        r, t = tf.transform.rotation, tf.transform.translation
        return quat_to_R(r.w, r.x, r.y, r.z), np.array([t.x, t.y, t.z])

    def _observe(self):
        """New frame -> {colour: (xy cone centre in pelvis frame, clipped)}; None if no new frame."""
        with self._lock:
            rgb, depth, K = self._rgb, self._depth, self._K
        if rgb is None or depth is None or K is None:
            return None
        if rgb[0] == self._last_frame_stamp or abs(rgb[0] - depth[0]) > 0.15:
            return None
        self._last_frame_stamp = rgb[0]
        rgb, depth = rgb[1], depth[1]
        if depth.shape != rgb.shape[:2]:
            depth = cv2.resize(depth, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        T = self._cam_to_base()
        if T is None:
            return None
        R, t = T
        dets = detect_cones(rgb, depth, K)
        self._save_debug(rgb, dets)
        cones = {}
        for color, d in dets.items():
            xy = (R @ d.point_cam + t)[:2]
            r = float(np.linalg.norm(xy))
            if 0.2 < r < 8.0:
                cones[color] = (xy * (r + CONE_RADIUS) / r, d.clipped)
        return cones

    def _save_debug(self, rgb, dets) -> None:
        if not self._debug_dir or time.monotonic() - self._debug_t < 1.0:
            return
        self._debug_t = time.monotonic()
        os.makedirs(self._debug_dir, exist_ok=True)
        cv2.imwrite(os.path.join(self._debug_dir, f"m2_{int(self._debug_t * 10)}.png"),
                    draw_debug(rgb, dets, self._target))

    @staticmethod
    def _goal_from(cones: dict, target: str):
        """Goal = target cone + STANDOFF along the cone-row normal that points at the robot."""
        c = cones[target][0]
        others = [v[0] for k, v in cones.items() if k != target]
        if others:
            pts = np.array([c, *others])
            _, _, vt = np.linalg.svd(pts - pts.mean(axis=0))
            n = np.array([-vt[0][1], vt[0][0]])
        else:
            n = -c / np.linalg.norm(c)
        if np.dot(n, -c) < 0:
            n = -n
        return c + STANDOFF * n, c

    # ---------------- control ----------------
    def _drive(self, goal: np.ndarray, cone: np.ndarray):
        yaw_err = math.atan2(cone[1], cone[0])            # keep facing the cone
        vx = float(np.clip(KP_LIN * goal[0], -VX_BACK, VX_MAX))
        vy = float(np.clip(KP_LIN * goal[1], -VY_MAX, VY_MAX))
        speed = math.hypot(vx, vy)
        if 0 < speed < V_MIN:
            vx, vy = vx * V_MIN / speed, vy * V_MIN / speed
        if abs(yaw_err) > 0.6:                              # badly misaligned: turn first
            vx, vy = 0.3 * vx, 0.3 * vy
        wz = float(np.clip(KP_YAW * yaw_err, -WZ_MAX, WZ_MAX))
        self.cmd_vel(vx, vy, wz)
        return vx, vy, wz

    def _attempt(self, color: str, t_end: float) -> str:
        """One try from the current spawn. Returns 'done' | 'respawn' | 'timeout'."""
        goal = cone = None
        cmd = (0.0, 0.0, 0.0)
        last_seen = -1e9
        search_t0 = None
        search_dir = 1.0
        last_log = 0.0
        tick = time.monotonic()
        period = 1.0 / LOOP_HZ

        while time.monotonic() < t_end:
            if self._respawned.is_set():
                self.stop()
                return "respawn"
            now = time.monotonic()
            dt, tick = now - tick, now

            if goal is not None:                            # dead-reckon between frames
                goal, cone = propagate(goal, cmd, dt), propagate(cone, cmd, dt)

            obs = self._observe()
            if obs and color in obs and not obs[color][1]:
                goal, cone = self._goal_from(obs, color)
                if now - last_seen > LOST_S:
                    self.log(f"[mission 2] {color} cone at ({cone[0]:.2f}, {cone[1]:.2f}) "
                             f"seen with {sorted(obs)}")
                last_seen = now
                search_t0 = None

            far_and_lost = goal is not None and now - last_seen > LOST_S \
                and np.linalg.norm(cone) > NEAR_CONE
            dr_too_long = goal is not None and now - last_seen > DR_LIMIT_S
            if goal is None or far_and_lost or dr_too_long:
                if goal is not None:
                    search_dir = 1.0 if cone[1] >= 0 else -1.0
                    goal = cone = None
                search_t0 = search_t0 or now
                if now - search_t0 > SEARCH_TIMEOUT_S:
                    self.stop()
                    return "timeout"
                cmd = (0.0, 0.0, SEARCH_WZ * search_dir)
                self.cmd_vel(*cmd)
            elif np.linalg.norm(goal) < GOAL_TOL:
                self.stop()
                time.sleep(1.0)                             # settle inside the box
                return "done"
            else:
                cmd = self._drive(goal, cone)

            if now - last_log > 1.0 and goal is not None:
                last_log = now
                self.log(f"[mission 2] goal ({goal[0]:+.2f}, {goal[1]:+.2f}) "
                         f"cone {np.linalg.norm(cone):.2f} m "
                         f"{'visual' if now - last_seen < 0.3 else 'dead-reckon'}")
            time.sleep(max(0.0, period - (time.monotonic() - now)))
        self.stop()
        return "timeout"

    def run(self) -> MissionResult:
        self.begin_mission(2)
        color = parse_color(self.params.get("color"))
        if color is None and self.m2_color:
            color = parse_color(self.m2_color)              # practice runs only
        self._target = color
        self.log(f"[mission 2] target cone: {color}")
        if color is None:
            return self.result(reached=False, reason="no colour in command")

        t_end = time.monotonic() + TIME_LIMIT_S
        outcome = "timeout"
        while time.monotonic() < t_end:
            self._respawned.clear()
            outcome = self._attempt(color, t_end)
            if outcome != "respawn":
                break
            self.log("[mission 2] respawned: cones reshuffled, searching again")
            time.sleep(1.0)
        self.stop()
        self.log(f"[mission 2] finished: {outcome}")
        return self.result(color=color, reached=outcome == "done")


if __name__ == "__main__":
    raise SystemExit(run_standalone(Mission2))
