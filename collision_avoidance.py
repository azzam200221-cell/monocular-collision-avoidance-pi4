#!/usr/bin/env python3
"""
Collision avoidance robot using a camera-only free-space controller.

The control loop is built around three pieces:
1. A floor-model-based perception pipeline in the lower image ROI
2. Bird's-eye free-space gap extraction
3. A reactive controller that prefers forward motion, then drift/turn,
   and only uses a short reverse pulse as a last resort

View the debug stream at: http://<PI_IP>:5000
"""

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import os
import threading
import time

import cv2
import numpy as np
import pigpio
from flask import Flask, Response
from picamera2 import Picamera2

try:
    from ai_edge_litert.interpreter import Interpreter as _Interp

    class _TFLiteModule:
        Interpreter = _Interp

    tflite = _TFLiteModule()
    TFLITE_BACKEND = "ai-edge-litert"
except ImportError:
    try:
        import tflite_runtime.interpreter as tflite

        TFLITE_BACKEND = "tflite-runtime"
    except ImportError:
        try:
            import tensorflow as tf

            tflite = tf.lite
            TFLITE_BACKEND = "tensorflow"
        except ImportError:
            tflite = None
            TFLITE_BACKEND = None


# =========================================================
# TUNING CONSTANTS
# =========================================================
MAIN_FRAME_SIZE = (640, 480)
STARTUP_FRAMES = 35
CONTROL_INTERVAL = 0.08

FORWARD_SPEED = 56
MIN_FORWARD_SPEED = 32
TURN_SPEED = 66
TURN_PIVOT_SPEED = 44
REVERSE_SPEED = 50
DRIFT_RATIO = 0.72
REVERSE_TURN_DELTA = 12
MIN_ACTIVE_PWM = 38
PWM_SLEW_STEP = 24
SIGN_CHANGE_STEP = 40
MIDAS_MODEL_PATH = os.path.expanduser("~/midas_v21_small.tflite")
MAP_MEMORY_PATH = os.path.expanduser("~/collision_robot_map_memory.npz")


# =========================================================
# WEB STREAMING GLOBALS
# =========================================================
debug_frame = None
perception_frame = None
frame_lock = threading.Lock()
app = Flask(__name__)


def clamp01(value: float) -> float:
    return float(max(0.0, min(1.0, value)))


# =========================================================
# DATA CLASSES
# =========================================================
@dataclass
class VisionConfig:
    process_size: Tuple[int, int] = (320, 240)
    roi_top_ratio: float = 0.56
    bev_size: Tuple[int, int] = (180, 220)   # width, height
    trap_top_y_ratio: float = 0.72
    trap_top_half_width_ratio: float = 0.16
    trap_bottom_margin_ratio: float = 0.04
    floor_alpha: float = 0.08
    warmup_alpha: float = 0.24
    max_floor_profiles: int = 4
    min_component_area: int = 55
    min_floor_component_area: int = 120
    transition_min_area: int = 180
    transition_min_width_ratio: float = 0.18
    robot_half_width_px: int = 14
    gap_min_width: int = 28
    min_column_clearance: int = 22
    center_band_width: int = 28
    safe_update_clearance: float = 0.40
    flow_update_hazard_max: float = 0.35
    flow_mag_norm: float = 2.3
    looming_norm: float = 1.6


@dataclass
class FlowState:
    ready: bool = False
    left_mag: float = 0.0
    center_mag: float = 0.0
    right_mag: float = 0.0
    looming: float = 0.0
    hazard: float = 0.0


@dataclass
class DepthState:
    ready: bool = False
    scores: Tuple[float, float, float] = (0.0, 0.0, 0.0)
    wall_detected: Tuple[bool, bool, bool] = (False, False, False)
    center_score: float = 0.0
    veto_forward: bool = False
    age_s: float = 999.0
    depth_map: Optional[np.ndarray] = None


@dataclass
class GapState:
    start: int
    end: int
    width: int
    clearance_px: float
    clearance_norm: float
    center_x: float
    offset_norm: float
    score: float
    is_center: bool


@dataclass
class FloorProfile:
    lab_med: np.ndarray
    lab_mad: np.ndarray
    grad_med: float
    grad_mad: float
    support: float = 1.0


@dataclass
class PerceptionState:
    model_ready: bool = False
    confidence: float = 0.0
    floor_coverage: float = 0.0
    floor_profile_count: int = 0
    center_floor_extent_norm: float = 0.0
    obstacle_ratio: float = 0.0
    center_clearance_px: float = 0.0
    center_clearance_norm: float = 0.0
    center_gap: Optional[GapState] = None
    best_gap: Optional[GapState] = None
    gaps: List[GapState] = field(default_factory=list)
    flow: FlowState = field(default_factory=FlowState)
    depth: DepthState = field(default_factory=DepthState)
    floor_mask: Optional[np.ndarray] = None
    obstacle_mask: Optional[np.ndarray] = None
    bev_obstacle: Optional[np.ndarray] = None
    bev_free: Optional[np.ndarray] = None
    clearance_profile: Optional[np.ndarray] = None
    process_frame: Optional[np.ndarray] = None
    roi_top: int = 0
    warp_src: Optional[np.ndarray] = None
    floor_update_allowed: bool = False
    note: str = ""


# =========================================================
# MOTOR DRIVER  (L298N via pigpio)
# =========================================================
class MotorDriver:
    ENA, IN1, IN2 = 12, 5, 6
    ENB, IN3, IN4 = 13, 19, 26
    MAX_PWM = 70

    def __init__(self):
        self.pi = pigpio.pi()
        if not self.pi.connected:
            raise RuntimeError("pigpio daemon not running - run: sudo pigpiod")
        self.current_left = 0
        self.current_right = 0
        for pin in [self.IN1, self.IN2, self.IN3, self.IN4]:
            self.pi.set_mode(pin, pigpio.OUTPUT)
        self.pi.set_PWM_frequency(self.ENA, 1000)
        self.pi.set_PWM_frequency(self.ENB, 1000)
        self.stop()
        print("[Motor] Ready (pigpio 1 kHz PWM)")

    def _enforce_deadband(self, speed: int) -> int:
        if speed == 0:
            return 0
        if abs(speed) < MIN_ACTIVE_PWM:
            return int(np.sign(speed) * MIN_ACTIVE_PWM)
        return int(speed)

    def _slew(self, current: int, target: int) -> int:
        if current == target:
            return current

        # When changing direction, decay to zero first to avoid harsh reversals.
        if current != 0 and target != 0 and np.sign(current) != np.sign(target):
            if abs(current) <= SIGN_CHANGE_STEP:
                return int(target)
            delta = min(abs(current), SIGN_CHANGE_STEP)
            return int(current - np.sign(current) * delta)

        delta = target - current
        if abs(delta) <= PWM_SLEW_STEP:
            return int(target)
        return int(current + np.sign(delta) * PWM_SLEW_STEP)

    def _set(self, ena: int, in1: int, in2: int, speed: int):
        speed = max(-self.MAX_PWM, min(self.MAX_PWM, int(speed)))
        duty = int(abs(speed) * 255 / 100)
        if speed > 0:
            self.pi.write(in1, 1)
            self.pi.write(in2, 0)
        elif speed < 0:
            self.pi.write(in1, 0)
            self.pi.write(in2, 1)
        else:
            self.pi.write(in1, 0)
            self.pi.write(in2, 0)
        self.pi.set_PWM_dutycycle(ena, duty)

    def drive(self, left: int, right: int):
        left_target = self._enforce_deadband(left)
        right_target = self._enforce_deadband(right)

        next_left = self._slew(self.current_left, left_target)
        next_right = self._slew(self.current_right, right_target)

        if left_target != 0 and np.sign(next_left) == np.sign(left_target):
            next_left = self._enforce_deadband(next_left)
        if right_target != 0 and np.sign(next_right) == np.sign(right_target):
            next_right = self._enforce_deadband(next_right)

        self.current_left = next_left
        self.current_right = next_right
        self._set(self.ENA, self.IN1, self.IN2, self.current_left)
        self._set(self.ENB, self.IN3, self.IN4, self.current_right)

    def stop(self):
        self.current_left = 0
        self.current_right = 0
        self._set(self.ENA, self.IN1, self.IN2, 0)
        self._set(self.ENB, self.IN3, self.IN4, 0)

    def cleanup(self):
        self.stop()
        self.pi.stop()


# =========================================================
# OPENCV VISUAL MAP
# =========================================================
class VisualOdometryMap:
    """
    Lightweight OpenCV visual-odometry map.

    This is not a full research-grade SLAM implementation, but it restores
    a SLAM-style local map using OpenCV feature tracking so the project still
    exposes camera-based spatial context for demos and supervisor review.
    """

    def __init__(self, map_size: int = 160):
        self.map_size = map_size
        self.memory_path = MAP_MEMORY_PATH
        self.save_interval_s = 5.0
        self.forward_range_px = map_size * 0.34
        self.lateral_range_px = map_size * 0.22
        self._frame_id = 0
        self._prev_gray = None
        self._prev_pts = None
        self.reset()

    def reset(self):
        self.x = self.map_size / 2.0
        self.y = self.map_size * 0.78
        self.theta = -np.pi / 2.0
        self.path: List[Tuple[int, int]] = []
        self.track_count = 0
        self.quality = 0.0
        self.last_rotation = 0.0
        self.obstacle_grid = np.zeros((self.map_size, self.map_size), dtype=np.float32)
        self.free_grid = np.zeros((self.map_size, self.map_size), dtype=np.float32)
        self.obstacle_count = 0
        self.last_save_ts = 0.0
        self._prev_gray = None
        self._prev_pts = None

    def _project_bev_points(self, mask: np.ndarray, stride: int = 4) -> Tuple[np.ndarray, np.ndarray]:
        if mask is None or mask.size == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

        sampled = mask[::stride, ::stride]
        ys, xs = np.nonzero(sampled > 0)
        if ys.size == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32)

        ys = ys.astype(np.float32) * stride
        xs = xs.astype(np.float32) * stride
        bev_h, bev_w = mask.shape
        forward = 3.0 + ((bev_h - 1 - ys) / max(bev_h - 1, 1)) * self.forward_range_px
        lateral = ((xs / max(bev_w - 1, 1)) - 0.5) * (self.lateral_range_px * 2.0)

        cos_t = np.cos(self.theta)
        sin_t = np.sin(self.theta)
        cos_r = np.cos(self.theta + np.pi / 2.0)
        sin_r = np.sin(self.theta + np.pi / 2.0)

        gx = self.x + forward * cos_t + lateral * cos_r
        gy = self.y + forward * sin_t + lateral * sin_r

        gx = np.clip(np.round(gx).astype(np.int32), 0, self.map_size - 1)
        gy = np.clip(np.round(gy).astype(np.int32), 0, self.map_size - 1)
        return gx, gy

    def _integrate_perception(self, perception: Optional[PerceptionState]):
        self.obstacle_grid *= 0.996
        self.free_grid *= 0.994

        if perception is None or perception.bev_obstacle is None or perception.bev_free is None:
            self.obstacle_count = int(np.count_nonzero(self.obstacle_grid > 0.30))
            return

        obs_x, obs_y = self._project_bev_points(perception.bev_obstacle, stride=3)
        if obs_x.size > 0:
            obs_hits = np.zeros_like(self.obstacle_grid, dtype=np.uint8)
            obs_hits[obs_y, obs_x] = 255
            obs_hits = cv2.dilate(obs_hits, np.ones((3, 3), np.uint8), iterations=1)
            obs_float = obs_hits.astype(np.float32) / 255.0
            self.obstacle_grid = np.maximum(self.obstacle_grid, obs_float * 0.95)

        free_mask = perception.bev_free.copy()
        if perception.best_gap is not None:
            gap = perception.best_gap
            focused = np.zeros_like(free_mask)
            x0 = max(0, gap.start - 6)
            x1 = min(free_mask.shape[1], gap.end + 7)
            focused[:, x0:x1] = free_mask[:, x0:x1]
            free_mask = focused

        free_x, free_y = self._project_bev_points(free_mask, stride=5)
        if free_x.size > 0:
            free_hits = np.zeros_like(self.free_grid, dtype=np.uint8)
            free_hits[free_y, free_x] = 255
            free_hits = cv2.dilate(free_hits, np.ones((5, 5), np.uint8), iterations=1)
            free_float = free_hits.astype(np.float32) / 255.0
            self.free_grid = np.maximum(self.free_grid, free_float * 0.75)
            self.obstacle_grid = np.clip(self.obstacle_grid - free_float * 0.22, 0.0, 1.0)

        self.obstacle_count = int(np.count_nonzero(self.obstacle_grid > 0.32))

    def save_snapshot(self, force: bool = False):
        now = time.time()
        if not force and (now - self.last_save_ts) < self.save_interval_s:
            return
        try:
            np.savez_compressed(
                self.memory_path,
                obstacle_grid=self.obstacle_grid.astype(np.float32),
                free_grid=self.free_grid.astype(np.float32),
                path=np.array(self.path, dtype=np.int16),
                pose=np.array([self.x, self.y, self.theta], dtype=np.float32),
                saved_at=np.array([now], dtype=np.float64),
            )
            self.last_save_ts = now
        except Exception as exc:
            print(f"[Map] Save failed: {exc}")

    def _detect_features(self, gray: np.ndarray):
        self._prev_pts = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=160,
            qualityLevel=0.01,
            minDistance=8,
            blockSize=7,
        )
        self._prev_gray = gray

    def _command_turn_rate(self, direction: str) -> float:
        if direction == "TURN_LEFT":
            return -0.16
        if direction == "TURN_RIGHT":
            return 0.16
        if direction == "DRIFT_LEFT":
            return -0.05
        if direction == "DRIFT_RIGHT":
            return 0.05
        if direction == "REVERSE_LEFT":
            return -0.10
        if direction == "REVERSE_RIGHT":
            return 0.10
        return 0.0

    def _command_step(self, direction: str, speed_scale: float) -> float:
        move = max(0.35, speed_scale)
        if direction == "FORWARD":
            return 2.6 * move
        if direction.startswith("DRIFT_"):
            return 1.9 * move
        if direction.startswith("TURN_"):
            return 0.55
        if direction.startswith("REVERSE_"):
            return -1.2
        return 0.0

    def update(
        self,
        frame: np.ndarray,
        direction: str,
        speed_scale: float,
        perception: Optional[PerceptionState] = None,
    ):
        self._frame_id += 1

        gray_full = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        h, _ = gray_full.shape
        gray = gray_full[int(h * 0.12):int(h * 0.72), :]

        if gray.size == 0:
            return

        if self._prev_gray is None or self._prev_pts is None or len(self._prev_pts) < 24:
            self._integrate_perception(perception)
            self.save_snapshot()
            self._detect_features(gray)
            return

        next_pts, status, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_gray,
            gray,
            self._prev_pts,
            None,
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03),
        )

        if next_pts is None or status is None:
            self._integrate_perception(perception)
            self.save_snapshot()
            self._detect_features(gray)
            return

        mask = status.reshape(-1) == 1
        good_prev = self._prev_pts[mask]
        good_next = next_pts[mask]
        self.track_count = int(len(good_next))

        rotation_hint = 0.0
        inlier_ratio = 0.0
        if len(good_next) >= 12:
            affine, inliers = cv2.estimateAffinePartial2D(
                good_prev,
                good_next,
                method=cv2.RANSAC,
                ransacReprojThreshold=3.0,
            )
            if affine is not None:
                rotation_hint = float(np.arctan2(affine[1, 0], affine[0, 0]))
                if inliers is not None and inliers.size > 0:
                    inlier_ratio = float(np.mean(inliers))

        self.last_rotation = rotation_hint
        tracked_quality = min(1.0, self.track_count / 80.0)
        target_quality = 0.55 * tracked_quality + 0.45 * inlier_ratio
        self.quality = self.quality * 0.70 + target_quality * 0.30

        self.theta += self._command_turn_rate(direction)
        self.theta += np.clip(-rotation_hint * 0.55, -0.08, 0.08)
        self.theta = (self.theta + np.pi) % (2 * np.pi) - np.pi

        step = self._command_step(direction, speed_scale)
        step *= 0.75 + 0.25 * self.quality
        self.x += step * np.cos(self.theta)
        self.y += step * np.sin(self.theta)
        self.x = float(np.clip(self.x, 8, self.map_size - 8))
        self.y = float(np.clip(self.y, 8, self.map_size - 8))
        self.path.append((int(self.x), int(self.y)))
        if len(self.path) > 500:
            self.path.pop(0)

        if self._frame_id % 5 == 0 or self.track_count < 30:
            self._detect_features(gray)
        else:
            self._prev_gray = gray
            self._prev_pts = good_next.reshape(-1, 1, 2)

        self._integrate_perception(perception)
        self.save_snapshot()

    def render(self, size: int = 160) -> np.ndarray:
        img = np.zeros((self.map_size, self.map_size, 3), dtype=np.uint8)
        img[:, :] = (34, 34, 34)

        for step in range(20, self.map_size, 20):
            cv2.line(img, (step, 0), (step, self.map_size - 1), (48, 48, 48), 1)
            cv2.line(img, (0, step), (self.map_size - 1, step), (48, 48, 48), 1)

        free_layer = np.clip(self.free_grid * 110.0, 0, 110).astype(np.uint8)
        obs_layer = np.clip(self.obstacle_grid * 255.0, 0, 255).astype(np.uint8)
        img[:, :, 1] = np.maximum(img[:, :, 1], free_layer)
        img[:, :, 2] = np.maximum(img[:, :, 2], obs_layer)

        for idx in range(1, len(self.path)):
            cv2.line(img, self.path[idx - 1], self.path[idx], (255, 120, 0), 1)

        rx, ry = int(self.x), int(self.y)
        cv2.circle(img, (rx, ry), 4, (0, 255, 0), -1)
        tip = (
            int(rx + 11 * np.cos(self.theta)),
            int(ry + 11 * np.sin(self.theta)),
        )
        cv2.arrowedLine(img, (rx, ry), tip, (0, 255, 255), 2, tipLength=0.35)

        cv2.putText(img, f"trk:{self.track_count}", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
        cv2.putText(img, f"q:{self.quality:.2f}", (6, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)
        cv2.putText(img, f"obs:{self.obstacle_count}", (6, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 140, 255), 1)

        return cv2.resize(img, (size, size), interpolation=cv2.INTER_NEAREST)


# =========================================================
# OPTIONAL MIDAS DEPTH VETO
# =========================================================
class DepthChecker:
    """
    Optional MiDaS v2.1 Small TFLite wrapper.

    The depth signal is used only as a safety veto for close plain walls and
    same-color obstacles that the floor-gap pipeline may treat as open space.
    """

    wall_threshold = 0.55
    warn_threshold = 0.48

    def __init__(self, model_path: str = MIDAS_MODEL_PATH):
        self.model_path = model_path
        self.ready = False
        self.interval = 0.80
        self._latest_frame = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._thread = None
        self._depth_scores = [0.0, 0.0, 0.0]
        self._wall_detected = [False, False, False]
        self._last_depth_map = None
        self._last_update_ts = 0.0
        self._load()

    def _load(self):
        if tflite is None:
            print("[Depth] No TFLite backend - MiDaS disabled")
            return
        if not os.path.exists(self.model_path):
            print(f"[Depth] Model not found at {self.model_path} - MiDaS disabled")
            print("        Install model: wget https://github.com/isl-org/MiDaS/releases/download/v2_1/model_opt.tflite -O ~/midas_v21_small.tflite")
            return
        try:
            self.interpreter = tflite.Interpreter(model_path=self.model_path)
            self.interpreter.allocate_tensors()
            self.input_details = self.interpreter.get_input_details()
            self.output_details = self.interpreter.get_output_details()
            self.ready = True
            print(f"[Depth] MiDaS loaded ({TFLITE_BACKEND})")
        except Exception as exc:
            print(f"[Depth] Failed to load MiDaS: {exc}")

    def start(self):
        if not self.ready:
            return
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        print(f"[Depth] Thread started (every {self.interval:.2f}s)")

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)

    def update_frame(self, frame: np.ndarray):
        if not self.ready:
            return
        with self._lock:
            self._latest_frame = frame.copy()

    def snapshot(self) -> DepthState:
        with self._lock:
            depth_map = None if self._last_depth_map is None else self._last_depth_map.copy()
            scores = tuple(float(value) for value in self._depth_scores)
            walls = tuple(bool(value) for value in self._wall_detected)
            age_s = time.time() - self._last_update_ts if self._last_update_ts > 0 else 999.0

        center_score = scores[1]
        is_ready = self.ready and depth_map is not None and age_s < 4.0
        veto_forward = is_ready and center_score >= self.wall_threshold
        return DepthState(
            ready=is_ready,
            scores=scores,
            wall_detected=walls,
            center_score=center_score,
            veto_forward=veto_forward,
            age_s=age_s,
            depth_map=depth_map,
        )

    def _loop(self):
        while not self._stop.is_set():
            with self._lock:
                frame = None if self._latest_frame is None else self._latest_frame.copy()
            if frame is not None:
                self._infer(frame)
            self._stop.wait(self.interval)

    def _infer(self, frame: np.ndarray):
        try:
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)
            img = (img.astype(np.float32) / 127.5) - 1.0
            img = np.expand_dims(img, axis=0)

            self.interpreter.set_tensor(self.input_details[0]["index"], img)
            self.interpreter.invoke()
            raw = self.interpreter.get_tensor(self.output_details[0]["index"]).squeeze()

            d_min = float(raw.min())
            d_max = float(raw.max())
            depth = (raw - d_min) / (d_max - d_min + 1e-6)

            h, w = depth.shape
            roi = depth[int(h * 0.48):, :]
            third = max(w // 3, 1)
            scores = [
                float(np.mean(roi[:, :third])),
                float(np.mean(roi[:, third:2 * third])),
                float(np.mean(roi[:, 2 * third:])),
            ]
            walls = [score >= self.wall_threshold for score in scores]

            with self._lock:
                self._depth_scores = scores
                self._wall_detected = walls
                self._last_depth_map = depth.astype(np.float32)
                self._last_update_ts = time.time()
        except Exception as exc:
            print(f"[Depth] Inference error: {exc}")


# =========================================================
# CAMERA-ONLY PERCEPTION
# =========================================================
class PerceptionPipeline:
    def __init__(self, config: Optional[VisionConfig] = None):
        self.cfg = config or VisionConfig()

        self.floor_profiles: List[FloorProfile] = []

        self._prev_roi_gray = None
        self._last_flow = FlowState()
        self._last_gap_center = None
        self._gap_memory_age = 999
        self._frame_index = 0
        self._warmup_count = 0

        self.cam_K = None
        self.cam_D = None
        self._load_calibration()

    def _load_calibration(self):
        try:
            fs = cv2.FileStorage(
                os.path.expanduser("~/calibration/camera_params.yaml"),
                cv2.FILE_STORAGE_READ,
            )
            self.cam_K = fs.getNode("K").mat()
            self.cam_D = fs.getNode("D").mat()
            fs.release()
            if self.cam_K is not None and self.cam_D is not None:
                print("[Vision] Camera calibration loaded")
            else:
                print("[Vision] Calibration file found but incomplete")
        except Exception:
            print("[Vision] No calibration found, running without undistort")

    def _get_process_frame(self, frame: np.ndarray) -> np.ndarray:
        corrected = frame
        if self.cam_K is not None and self.cam_D is not None:
            corrected = cv2.undistort(frame, self.cam_K, self.cam_D)
        return cv2.resize(corrected, self.cfg.process_size, interpolation=cv2.INTER_AREA)

    def _seed_mask(self, shape: Tuple[int, int]) -> np.ndarray:
        h, w = shape
        mask = np.zeros((h, w), dtype=bool)
        y0 = int(h * 0.70)
        y1 = h
        left_x0 = int(w * 0.03)
        left_x1 = int(w * 0.22)
        right_x0 = int(w * 0.78)
        right_x1 = int(w * 0.97)
        mask[y0:y1, left_x0:left_x1] = True
        mask[y0:y1, right_x0:right_x1] = True
        return mask

    def _seed_masks(self, shape: Tuple[int, int]) -> List[np.ndarray]:
        h, w = shape
        y0 = int(h * 0.70)
        y1 = h
        spans = [
            (int(w * 0.03), int(w * 0.22)),
            (int(w * 0.78), int(w * 0.97)),
        ]
        masks = []
        for x0, x1 in spans:
            mask = np.zeros((h, w), dtype=bool)
            mask[y0:y1, x0:x1] = True
            masks.append(mask)
        return masks

    def _make_floor_profile(
        self, lab_samples: np.ndarray, grad_samples: np.ndarray
    ) -> Optional[FloorProfile]:
        if lab_samples.size == 0 or grad_samples.size == 0:
            return None

        lab_med = np.median(lab_samples, axis=0).astype(np.float32)
        lab_mad = np.median(np.abs(lab_samples - lab_med), axis=0).astype(np.float32)
        grad_med = float(np.median(grad_samples))
        grad_mad = float(np.median(np.abs(grad_samples - grad_med)))

        return FloorProfile(
            lab_med=lab_med,
            lab_mad=np.maximum(lab_mad, np.array([5.0, 3.0, 3.0], dtype=np.float32)),
            grad_med=grad_med,
            grad_mad=max(grad_mad, 5.0),
            support=1.0,
        )

    def _profile_distance(self, existing: FloorProfile, candidate: FloorProfile) -> float:
        lab_tol = np.maximum(existing.lab_mad + candidate.lab_mad, np.array([14.0, 10.0, 10.0], dtype=np.float32))
        lab_delta = np.abs(existing.lab_med - candidate.lab_med) / lab_tol
        grad_tol = max(existing.grad_mad + candidate.grad_mad, 14.0)
        grad_delta = abs(existing.grad_med - candidate.grad_med) / grad_tol
        return float(np.mean(lab_delta) + grad_delta)

    def _merge_floor_profile(
        self, candidate: FloorProfile, alpha: float, allow_new: bool = True
    ) -> bool:
        if not self.floor_profiles:
            self.floor_profiles.append(candidate)
            return True

        distances = [self._profile_distance(profile, candidate) for profile in self.floor_profiles]
        best_idx = int(np.argmin(distances))
        best_profile = self.floor_profiles[best_idx]
        best_distance = distances[best_idx]

        if best_distance < 1.35:
            best_profile.lab_med = best_profile.lab_med * (1.0 - alpha) + candidate.lab_med * alpha
            best_profile.lab_mad = np.maximum(
                best_profile.lab_mad * (1.0 - alpha) + candidate.lab_mad * alpha,
                np.array([5.0, 3.0, 3.0], dtype=np.float32),
            )
            best_profile.grad_med = best_profile.grad_med * (1.0 - alpha) + candidate.grad_med * alpha
            best_profile.grad_mad = max(best_profile.grad_mad * (1.0 - alpha) + candidate.grad_mad * alpha, 5.0)
            best_profile.support = min(best_profile.support + 0.35, 6.0)
            return False

        if not allow_new:
            return False

        if len(self.floor_profiles) < self.cfg.max_floor_profiles:
            candidate.support = 1.4
            self.floor_profiles.append(candidate)
            return True

        weakest_idx = int(np.argmin([profile.support for profile in self.floor_profiles]))
        if self.floor_profiles[weakest_idx].support < 1.6 and best_distance > 1.85:
            candidate.support = 1.2
            self.floor_profiles[weakest_idx] = candidate
            return True

        return False

    def _integrate_floor_samples(
        self,
        lab_roi: np.ndarray,
        grad_roi: np.ndarray,
        sample_mask: np.ndarray,
        alpha: float,
        allow_new: bool = True,
    ) -> bool:
        lab_samples = lab_roi[sample_mask].reshape(-1, 3)
        grad_samples = grad_roi[sample_mask].reshape(-1)
        profile = self._make_floor_profile(lab_samples, grad_samples)
        if profile is None:
            return False
        return self._merge_floor_profile(profile, alpha, allow_new=allow_new)

    def _profile_match_mask(
        self, lab_roi: np.ndarray, grad_roi: np.ndarray, profile: FloorProfile
    ) -> np.ndarray:
        l_tol = max(profile.lab_mad[0] * 3.4, 22.0)
        a_tol = max(profile.lab_mad[1] * 4.0, 12.0)
        b_tol = max(profile.lab_mad[2] * 4.0, 12.0)
        g_tol = profile.grad_med + max(profile.grad_mad * 4.0, 26.0)

        diff = np.abs(lab_roi - profile.lab_med.reshape(1, 1, 3))
        color_ok = (
            (diff[:, :, 0] <= l_tol)
            & (diff[:, :, 1] <= a_tol)
            & (diff[:, :, 2] <= b_tol)
        )
        grad_ok = grad_roi <= g_tol
        return color_ok & grad_ok

    def _update_floor_model(
        self,
        lab_roi: np.ndarray,
        grad_roi: np.ndarray,
        force: bool = False,
        alpha: Optional[float] = None,
    ):
        mix = self.cfg.floor_alpha if alpha is None else alpha
        for seed_mask in self._seed_masks(lab_roi.shape[:2]):
            self._integrate_floor_samples(
                lab_roi,
                grad_roi,
                seed_mask,
                alpha=mix,
                allow_new=True if force or len(self.floor_profiles) < self.cfg.max_floor_profiles else True,
            )

    def _learn_transition_profiles(
        self,
        lab_roi: np.ndarray,
        grad_roi: np.ndarray,
        grad_x: np.ndarray,
        floor_mask: np.ndarray,
    ) -> bool:
        if not self.floor_profiles or np.count_nonzero(floor_mask) == 0:
            return False

        h, w = floor_mask.shape
        floor_grad = grad_roi[floor_mask > 0]
        base_grad = float(np.median(floor_grad)) if floor_grad.size > 0 else float(np.median(grad_roi))
        grad_limit = max(base_grad * 1.5, 26.0)
        vertical_limit = max(float(np.median(np.abs(grad_x))) * 2.4, 18.0)

        floor_zone = cv2.dilate(floor_mask, np.ones((11, 11), np.uint8))
        candidates = (
            (floor_mask == 0)
            & (floor_zone > 0)
            & (grad_roi <= grad_limit)
            & (np.abs(grad_x) <= vertical_limit)
        ).astype(np.uint8) * 255

        candidates = cv2.morphologyEx(candidates, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        candidates = cv2.morphologyEx(candidates, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(candidates, 8)
        learned = False

        for label in range(1, num_labels):
            area = int(stats[label, cv2.CC_STAT_AREA])
            left = int(stats[label, cv2.CC_STAT_LEFT])
            top = int(stats[label, cv2.CC_STAT_TOP])
            width = int(stats[label, cv2.CC_STAT_WIDTH])
            height = int(stats[label, cv2.CC_STAT_HEIGHT])
            if area < self.cfg.transition_min_area:
                continue

            component = labels == label
            touches_bottom = top + height >= h - 2
            near_bottom = top + height >= int(h * 0.82)
            wide_enough = width >= int(w * self.cfg.transition_min_width_ratio)
            if not wide_enough or not (touches_bottom or near_bottom):
                continue

            edge_ratio = float(np.mean(np.abs(grad_x)[component] > vertical_limit)) if np.any(component) else 0.0
            if edge_ratio > 0.16:
                continue

            center_bias = left <= w * 0.65 and (left + width) >= w * 0.35
            if not center_bias:
                continue

            learned |= self._integrate_floor_samples(
                lab_roi,
                grad_roi,
                component,
                alpha=max(self.cfg.floor_alpha, 0.12),
                allow_new=True,
            )

        return learned

    def _build_floor_mask(
        self, lab_roi: np.ndarray, grad_roi: np.ndarray
    ) -> Tuple[np.ndarray, float]:
        if not self.floor_profiles:
            return np.zeros(lab_roi.shape[:2], dtype=np.uint8), 0.0

        matched = np.zeros(lab_roi.shape[:2], dtype=bool)
        for profile in self.floor_profiles:
            matched |= self._profile_match_mask(lab_roi, grad_roi, profile)
        raw = np.uint8(matched) * 255

        raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw, 8)
        keep = np.zeros_like(raw)
        seed_mask = self._seed_mask(raw.shape)
        seed_labels = set(int(v) for v in np.unique(labels[seed_mask]))

        for label in range(1, num_labels):
            area = int(stats[label, cv2.CC_STAT_AREA])
            top = int(stats[label, cv2.CC_STAT_TOP])
            height = int(stats[label, cv2.CC_STAT_HEIGHT])
            touches_bottom = top + height >= raw.shape[0] - 2
            if area >= self.cfg.min_floor_component_area and (
                label in seed_labels or touches_bottom
            ):
                keep[labels == label] = 255

        floor_mask = keep
        seed_floor_ratio = float(np.mean(floor_mask[seed_mask] > 0))
        return floor_mask, seed_floor_ratio

    def _center_floor_extent(self, floor_mask: np.ndarray) -> float:
        h, w = floor_mask.shape
        if h == 0 or w == 0:
            return 0.0

        extents = np.zeros(w, dtype=np.float32)
        denom = float(max(h - 1, 1))
        for x in range(w):
            rows = np.flatnonzero(floor_mask[:, x] > 0)
            if rows.size > 0:
                extents[x] = 1.0 - (rows[0] / denom)

        band = max(10, w // 10)
        cx = w // 2
        x0 = max(0, cx - band)
        x1 = min(w, cx + band)
        if x1 <= x0:
            return 0.0

        return float(np.percentile(extents[x0:x1], 25))

    def _build_obstacle_mask(
        self, gray_roi: np.ndarray, grad_x: np.ndarray, floor_mask: np.ndarray
    ) -> np.ndarray:
        strong_vertical = np.abs(grad_x) > max(30.0, float(np.median(np.abs(grad_x)) * 3.5))
        h, w = floor_mask.shape
        raw = np.zeros_like(floor_mask)
        fallback_row = int(h * 0.58)

        # Unknown space above the visible floor frontier is not an obstacle.
        # Only intrusions below the floor frontier are treated as blocked.
        for x in range(w):
            floor_rows = np.flatnonzero(floor_mask[:, x] > 0)
            if floor_rows.size > 0:
                frontier = int(floor_rows[0])
                raw[frontier:, x] = np.uint8(
                    (floor_mask[frontier:, x] == 0) | strong_vertical[frontier:, x]
                ) * 255
            else:
                raw[fallback_row:, x] = np.uint8(strong_vertical[fallback_row:, x]) * 255

        raw = cv2.morphologyEx(raw, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))

        num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw, 8)
        clean = np.zeros_like(raw)

        for label in range(1, num_labels):
            area = int(stats[label, cv2.CC_STAT_AREA])
            top = int(stats[label, cv2.CC_STAT_TOP])
            width = int(stats[label, cv2.CC_STAT_WIDTH])
            height = int(stats[label, cv2.CC_STAT_HEIGHT])
            if area < self.cfg.min_component_area:
                continue

            component = labels == label
            edge_ratio = float(np.mean(strong_vertical[component])) if np.any(component) else 0.0
            near_bottom = top + height >= raw.shape[0] - 4

            if height < 6 and edge_ratio < 0.12 and not near_bottom:
                continue
            if width < 6 and area < self.cfg.min_component_area * 2:
                continue

            clean[component] = 255

        return clean

    def _warp_points(self, w: int, h: int, roi_top: int) -> np.ndarray:
        top_y = int(h * self.cfg.trap_top_y_ratio)
        top_half = int(w * self.cfg.trap_top_half_width_ratio)
        bottom_margin = int(w * self.cfg.trap_bottom_margin_ratio)
        center = w // 2

        top_y = max(top_y, roi_top + 8)
        src = np.float32(
            [
                [center - top_half, top_y],
                [center + top_half, top_y],
                [w - 1 - bottom_margin, h - 2],
                [bottom_margin, h - 2],
            ]
        )
        return src

    def _compute_flow(self, gray_roi: np.ndarray) -> FlowState:
        self._frame_index += 1

        if self._prev_roi_gray is None:
            self._prev_roi_gray = gray_roi
            self._last_flow = FlowState()
            return self._last_flow

        # Compute flow every other frame to keep the loop responsive.
        if self._frame_index % 2 == 1:
            self._prev_roi_gray = gray_roi
            return self._last_flow

        flow = cv2.calcOpticalFlowFarneback(
            self._prev_roi_gray,
            gray_roi,
            None,
            0.5,
            3,
            21,
            3,
            5,
            1.1,
            0,
        )
        self._prev_roi_gray = gray_roi

        fx = flow[:, :, 0]
        fy = flow[:, :, 1]
        mag = cv2.magnitude(fx, fy)
        h, w = mag.shape

        def robust_mean(region: np.ndarray) -> float:
            if region.size == 0:
                return 0.0
            clipped = np.clip(region, 0, np.percentile(region, 92))
            return float(np.mean(clipped))

        thirds = np.array_split(mag, 3, axis=1)
        left_mag = robust_mean(thirds[0])
        center_mag = robust_mean(thirds[1])
        right_mag = robust_mean(thirds[2])

        zone = flow[int(h * 0.32):, int(w * 0.28):int(w * 0.72)]
        zh, zw = zone.shape[:2]
        if zh > 0 and zw > 0:
            yy, xx = np.mgrid[0:zh, 0:zw].astype(np.float32)
            cx = (zw - 1) / 2.0
            cy = zh * 0.35
            vx = xx - cx
            vy = yy - cy
            norm = np.sqrt(vx * vx + vy * vy) + 1e-6
            ux = vx / norm
            uy = vy / norm
            radial = np.maximum(zone[:, :, 0] * ux + zone[:, :, 1] * uy, 0.0)
            bottom_weight = np.clip((yy - zh * 0.20) / max(zh * 0.80, 1.0), 0.0, 1.0)
            looming = float(np.mean(radial * bottom_weight))
        else:
            looming = 0.0

        center_norm = center_mag / self.cfg.flow_mag_norm
        looming_norm = looming / self.cfg.looming_norm
        hazard = clamp01(0.55 * center_norm + 0.45 * looming_norm)

        current = FlowState(
            ready=True,
            left_mag=left_mag,
            center_mag=center_mag,
            right_mag=right_mag,
            looming=looming,
            hazard=hazard,
        )

        if self._last_flow.ready:
            blend = 0.45
            current = FlowState(
                ready=True,
                left_mag=self._last_flow.left_mag * (1.0 - blend) + current.left_mag * blend,
                center_mag=self._last_flow.center_mag * (1.0 - blend) + current.center_mag * blend,
                right_mag=self._last_flow.right_mag * (1.0 - blend) + current.right_mag * blend,
                looming=self._last_flow.looming * (1.0 - blend) + current.looming * blend,
                hazard=self._last_flow.hazard * (1.0 - blend) + current.hazard * blend,
            )

        self._last_flow = current
        return current

    def _extract_gaps(
        self, bev_obstacle: np.ndarray
    ) -> Tuple[np.ndarray, List[GapState], Optional[GapState], Optional[GapState], np.ndarray, float]:
        bev_h, bev_w = bev_obstacle.shape
        inflated = cv2.dilate(
            bev_obstacle,
            np.ones((11, self.cfg.robot_half_width_px * 2 + 1), np.uint8),
            iterations=1,
        )
        inflated = cv2.morphologyEx(inflated, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))

        clearance = np.zeros(bev_w, dtype=np.float32)
        reversed_occ = inflated[::-1, :]
        for x in range(bev_w):
            hits = np.flatnonzero(reversed_occ[:, x] > 0)
            clearance[x] = float(hits[0]) if hits.size else float(bev_h)

        clearance = np.convolve(clearance, np.ones(7) / 7.0, mode="same").astype(np.float32)
        valid = clearance >= self.cfg.min_column_clearance

        center_x = bev_w / 2.0
        gaps: List[GapState] = []
        start = None

        for idx, flag in enumerate(valid):
            if flag and start is None:
                start = idx
            if start is not None and (not flag or idx == bev_w - 1):
                end = idx if flag and idx == bev_w - 1 else idx - 1
                width = end - start + 1
                if width >= self.cfg.gap_min_width:
                    segment = clearance[start:end + 1]
                    gap_center = 0.5 * (start + end)
                    offset_norm = (gap_center - center_x) / center_x
                    clearance_px = float(np.percentile(segment, 35))
                    clearance_norm = clearance_px / max(bev_h, 1)
                    width_norm = min(1.0, width / (bev_w * 0.48))
                    straight_bonus = 1.0 - min(abs(offset_norm), 1.0)
                    memory_bonus = 0.0
                    if self._last_gap_center is not None:
                        delta = abs(gap_center - self._last_gap_center)
                        memory_bonus = max(0.0, 1.0 - delta / (bev_w * 0.35)) * 0.18
                    is_center = start <= center_x <= end
                    score = (
                        1.15 * width_norm
                        + 1.45 * clearance_norm
                        + 0.85 * straight_bonus
                        + memory_bonus
                        + (0.18 if is_center else 0.0)
                    )
                    gaps.append(
                        GapState(
                            start=start,
                            end=end,
                            width=width,
                            clearance_px=clearance_px,
                            clearance_norm=clearance_norm,
                            center_x=gap_center,
                            offset_norm=offset_norm,
                            score=score,
                            is_center=is_center,
                        )
                    )
                start = None

        best_gap = max(gaps, key=lambda gap: gap.score) if gaps else None
        center_gap = next((gap for gap in gaps if gap.is_center), None)

        band = self.cfg.center_band_width // 2
        cx = int(center_x)
        x0 = max(0, cx - band)
        x1 = min(bev_w, cx + band)
        center_clearance = float(np.percentile(clearance[x0:x1], 25)) if x1 > x0 else 0.0

        if best_gap is not None:
            self._last_gap_center = best_gap.center_x
            self._gap_memory_age = 0
        else:
            self._gap_memory_age += 1
            if self._gap_memory_age > 4:
                self._last_gap_center = None

        return inflated, gaps, best_gap, center_gap, clearance, center_clearance

    def analyze(self, frame: np.ndarray) -> PerceptionState:
        small = self._get_process_frame(frame)
        h, w = small.shape[:2]
        roi_top = int(h * self.cfg.roi_top_ratio)
        roi = small[roi_top:, :]

        lab_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB).astype(np.float32)
        gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blur_gray = cv2.GaussianBlur(gray_roi, (5, 5), 0)
        grad_x = cv2.Sobel(blur_gray, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(blur_gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_roi = cv2.magnitude(grad_x, grad_y)

        if not self.floor_profiles:
            self._update_floor_model(lab_roi, grad_roi, force=True)

        self._warmup_count += 1
        if self._warmup_count <= STARTUP_FRAMES:
            self._update_floor_model(lab_roi, grad_roi, alpha=self.cfg.warmup_alpha)

        floor_roi, seed_floor_ratio = self._build_floor_mask(lab_roi, grad_roi)
        if self._learn_transition_profiles(lab_roi, grad_roi, grad_x, floor_roi):
            floor_roi, seed_floor_ratio = self._build_floor_mask(lab_roi, grad_roi)
        center_floor_extent_norm = self._center_floor_extent(floor_roi)
        obstacle_roi = self._build_obstacle_mask(blur_gray, grad_x, floor_roi)

        floor_mask = np.zeros((h, w), dtype=np.uint8)
        obstacle_mask = np.zeros((h, w), dtype=np.uint8)
        floor_mask[roi_top:, :] = floor_roi
        obstacle_mask[roi_top:, :] = obstacle_roi

        flow = self._compute_flow(gray_roi)

        src = self._warp_points(w, h, roi_top)
        bev_w, bev_h = self.cfg.bev_size
        dst = np.float32(
            [[0, 0], [bev_w - 1, 0], [bev_w - 1, bev_h - 1], [0, bev_h - 1]]
        )
        matrix = cv2.getPerspectiveTransform(src, dst)
        bev_obstacle = cv2.warpPerspective(
            obstacle_mask,
            matrix,
            (bev_w, bev_h),
            flags=cv2.INTER_NEAREST,
        )
        bev_obstacle = cv2.morphologyEx(bev_obstacle, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

        bev_blocked, gaps, best_gap, center_gap, clearance, center_clearance = self._extract_gaps(
            bev_obstacle
        )
        bev_free = np.where(bev_blocked > 0, 0, 255).astype(np.uint8)

        floor_coverage = float(np.mean(floor_roi > 0))
        bottom_floor = float(np.mean(floor_roi[int(floor_roi.shape[0] * 0.72):, :] > 0))
        confidence = clamp01(0.55 * seed_floor_ratio + 0.45 * min(bottom_floor / 0.58, 1.0))
        if best_gap is None:
            confidence *= 0.82

        center_clearance_norm = center_clearance / max(bev_h, 1)
        floor_update_allowed = (
            self._warmup_count > STARTUP_FRAMES
            and confidence > 0.46
            and center_clearance_norm > self.cfg.safe_update_clearance
            and flow.hazard < self.cfg.flow_update_hazard_max
        )
        if floor_update_allowed:
            self._update_floor_model(lab_roi, grad_roi)

        if self._warmup_count <= STARTUP_FRAMES:
            note = f"CALIBRATING {self._warmup_count}/{STARTUP_FRAMES}"
        elif confidence < 0.24 and center_floor_extent_norm < 0.28:
            note = "WALL CLOSE"
        elif confidence < 0.24:
            note = "LOW CONFIDENCE"
        elif best_gap is None:
            note = "NO SAFE GAP"
        elif center_gap is not None:
            note = "CENTER GAP"
        else:
            note = "SIDE GAP"

        return PerceptionState(
            model_ready=len(self.floor_profiles) > 0,
            confidence=confidence,
            floor_coverage=floor_coverage,
            floor_profile_count=len(self.floor_profiles),
            center_floor_extent_norm=center_floor_extent_norm,
            obstacle_ratio=float(np.mean(obstacle_roi > 0)),
            center_clearance_px=center_clearance,
            center_clearance_norm=center_clearance_norm,
            center_gap=center_gap,
            best_gap=best_gap,
            gaps=gaps,
            flow=flow,
            floor_mask=floor_mask,
            obstacle_mask=obstacle_mask,
            bev_obstacle=bev_blocked,
            bev_free=bev_free,
            clearance_profile=clearance,
            process_frame=small,
            roi_top=roi_top,
            warp_src=src,
            floor_update_allowed=floor_update_allowed,
            note=note,
        )


# =========================================================
# REACTIVE CONTROLLER
# =========================================================
class ReactiveController:
    def __init__(self):
        self.direction = "STOP"
        self.speed_scale = 0.0
        self._stop_count = 0
        self._reverse_frames = 0
        self._turn_recovery_frames = 0
        self._recovery_side = "LEFT"
        self._last_turn_side = "LEFT"
        self._commit_frames = 0
        self._commit_direction = None
        self._turn_stall_frames = 0
        self._turn_stall_side = None
        self._last_turn_offset = 0.0
        self._last_turn_clearance = 0.0
        self.reason = "BOOT"

    def _set_motion(self, direction: str, speed_scale: float, reason: str, commit: int = 0) -> str:
        self.direction = direction
        self.speed_scale = speed_scale
        self.reason = reason
        self._commit_direction = direction if commit > 0 else None
        self._commit_frames = commit
        return self.direction

    def _recovery_direction(self, reverse: bool) -> str:
        prefix = "REVERSE_" if reverse else "TURN_"
        return prefix + self._recovery_side

    def _choose_recovery_side(self, perception: PerceptionState) -> str:
        if perception.best_gap is not None:
            return "LEFT" if perception.best_gap.offset_norm < 0 else "RIGHT"
        if perception.flow.ready:
            return "LEFT" if perception.flow.left_mag <= perception.flow.right_mag else "RIGHT"
        return self._last_turn_side

    def _schedule_recovery(
        self,
        perception: PerceptionState,
        forced_side: Optional[str] = None,
        reason: str = "RECOVERY",
    ) -> str:
        self._recovery_side = forced_side or self._choose_recovery_side(perception)
        self._last_turn_side = self._recovery_side
        self._reverse_frames = 3
        self._turn_recovery_frames = 4
        self.direction = self._recovery_direction(reverse=True)
        self.speed_scale = 1.0
        self.reason = reason
        return self.direction

    def _reset_turn_stall(self):
        self._turn_stall_frames = 0
        self._turn_stall_side = None
        self._last_turn_offset = 0.0
        self._last_turn_clearance = 0.0

    def _track_turn_stall(self, side: str, best: GapState, center_clear: float) -> bool:
        hard_turn_case = center_clear < 0.12 and abs(best.offset_norm) > 0.55
        if not hard_turn_case:
            self._reset_turn_stall()
            return False

        same_side = side == self._turn_stall_side
        similar_offset = abs(best.offset_norm - self._last_turn_offset) < 0.08
        similar_clearance = abs(best.clearance_norm - self._last_turn_clearance) < 0.08

        if same_side and similar_offset and similar_clearance:
            self._turn_stall_frames += 1
        else:
            self._turn_stall_frames = 1
            self._turn_stall_side = side

        self._last_turn_offset = best.offset_norm
        self._last_turn_clearance = best.clearance_norm
        return self._turn_stall_frames >= 12

    def _stop_or_recover(self, perception: PerceptionState, reason: str) -> str:
        self._stop_count += 1
        self._commit_frames = 0
        self._commit_direction = None
        self.direction = "STOP"
        self.speed_scale = 0.0
        self.reason = reason
        if self._stop_count >= 6:
            self._stop_count = 0
            return self._schedule_recovery(perception, reason=reason)
        return self.direction

    def decide(self, perception: PerceptionState) -> str:
        if self._reverse_frames > 0:
            self._reverse_frames -= 1
            self.direction = self._recovery_direction(reverse=True)
            self.speed_scale = 1.0
            self.reason = "RECOVERY"
            return self.direction

        if self._turn_recovery_frames > 0:
            self._turn_recovery_frames -= 1
            self.direction = self._recovery_direction(reverse=False)
            self.speed_scale = 1.0
            self.reason = "RECOVERY"
            return self.direction

        best = perception.best_gap
        center = perception.center_gap
        hazard = perception.flow.hazard
        center_clear = perception.center_clearance_norm

        if self._commit_frames > 0 and self._commit_direction is not None:
            center_is_good = center is not None and center_clear > 0.60 and hazard < 0.35
            if not center_is_good:
                self._commit_frames -= 1
                self.direction = self._commit_direction
                self.reason = "COMMIT"
                return self.direction
            self._commit_frames = 0
            self._commit_direction = None

        if not perception.model_ready:
            return self._stop_or_recover(perception, "NO MODEL")

        if perception.confidence < 0.24 and perception.center_floor_extent_norm < 0.28:
            return self._stop_or_recover(perception, "WALL CLOSE")

        if best is None:
            if perception.confidence < 0.16:
                return self._stop_or_recover(perception, "LOW CONF")
            return self._stop_or_recover(perception, "NO GAP")

        if perception.confidence < 0.22:
            if abs(best.offset_norm) < 0.18 or perception.center_floor_extent_norm < 0.35:
                return self._stop_or_recover(perception, "LOW CONF")
            side = "LEFT" if best.offset_norm < 0 else "RIGHT"
            self._last_turn_side = side
            return self._set_motion("TURN_" + side, 1.0, "SEARCH TURN", commit=3)

        depth = perception.depth
        if depth.ready and depth.veto_forward:
            left_depth, _, right_depth = depth.scores
            if left_depth + 0.05 < right_depth:
                self._last_turn_side = "LEFT"
                return self._set_motion("TURN_LEFT", 1.0, "DEPTH VETO", commit=3)
            if right_depth + 0.05 < left_depth:
                self._last_turn_side = "RIGHT"
                return self._set_motion("TURN_RIGHT", 1.0, "DEPTH VETO", commit=3)
            return self._stop_or_recover(perception, "DEPTH WALL")

        if hazard > 0.84 and center_clear < 0.25 and center is None:
            return self._stop_or_recover(perception, "LOOMING")

        self._stop_count = 0
        self._commit_frames = 0
        self._commit_direction = None

        if center is not None and center_clear > 0.56 and hazard < 0.36:
            self._reset_turn_stall()
            speed = clamp01(0.58 + 0.48 * center_clear - 0.20 * hazard)
            speed = max(speed, MIN_FORWARD_SPEED / FORWARD_SPEED)
            if best is not None and abs(best.offset_norm) > 0.14 and best.score > center.score + 0.22:
                direction = "DRIFT_LEFT" if best.offset_norm < 0 else "DRIFT_RIGHT"
                self._last_turn_side = "LEFT" if best.offset_norm < 0 else "RIGHT"
                return self._set_motion(direction, speed, "BETTER OFFSET GAP", commit=2)
            return self._set_motion("FORWARD", speed, "CENTER CLEAR")

        if center is not None and center_clear > 0.42 and hazard < 0.55:
            self._reset_turn_stall()
            speed = clamp01(0.48 + 0.32 * center_clear - 0.24 * hazard)
            speed = max(speed, MIN_FORWARD_SPEED / FORWARD_SPEED)
            if best.score > center.score + 0.18 and abs(best.offset_norm) > 0.12:
                side = "LEFT" if best.offset_norm < 0 else "RIGHT"
                self._last_turn_side = side
                return self._set_motion("DRIFT_" + side, speed, "DRIFT TO GAP", commit=2)
            return self._set_motion("FORWARD", speed, "CAUTIOUS FORWARD")

        side = "LEFT" if best.offset_norm < 0 else "RIGHT"
        self._last_turn_side = side

        if abs(best.offset_norm) < 0.28 and best.clearance_norm > 0.44:
            self._reset_turn_stall()
            speed = clamp01(0.44 + 0.26 * best.clearance_norm)
            speed = max(speed, MIN_FORWARD_SPEED / FORWARD_SPEED)
            return self._set_motion("DRIFT_" + side, speed, "OFFSET GAP", commit=2)

        if best.clearance_norm < 0.18 and perception.confidence < 0.34:
            return self._stop_or_recover(perception, "TIGHT GAP")

        if self._track_turn_stall(side, best, center_clear):
            opposite = "RIGHT" if side == "LEFT" else "LEFT"
            return self._schedule_recovery(perception, forced_side=opposite, reason="TURN STALL")

        return self._set_motion("TURN_" + side, 1.0, "TURN TO GAP", commit=3)


# =========================================================
# MOTOR COMMAND TABLE
# =========================================================
def direction_to_pwm(direction: str, speed_scale: float = 1.0) -> Tuple[int, int]:
    scale = clamp01(speed_scale)
    forward = int(max(MIN_FORWARD_SPEED, FORWARD_SPEED * scale))
    drift_inner = int(max(MIN_FORWARD_SPEED, forward * DRIFT_RATIO))
    reverse_inner = REVERSE_SPEED - REVERSE_TURN_DELTA

    table = {
        "STOP": (0, 0),
        "FORWARD": (forward, forward),
        "DRIFT_LEFT": (drift_inner, forward),
        "DRIFT_RIGHT": (forward, drift_inner),
        "TURN_LEFT": (-TURN_PIVOT_SPEED, TURN_SPEED),
        "TURN_RIGHT": (TURN_SPEED, -TURN_PIVOT_SPEED),
        "REVERSE_LEFT": (-reverse_inner, -REVERSE_SPEED),
        "REVERSE_RIGHT": (-REVERSE_SPEED, -reverse_inner),
    }
    return table.get(direction, (0, 0))


# =========================================================
# MAIN ROBOT CLASS
# =========================================================
class CollisionAvoidanceRobot:
    def __init__(self):
        self.camera = Picamera2()
        cfg = self.camera.create_preview_configuration(main={"size": MAIN_FRAME_SIZE})
        self.camera.configure(cfg)
        self.camera.start()
        time.sleep(1.0)

        self.motors = MotorDriver()
        self.perception = PerceptionPipeline()
        self.controller = ReactiveController()
        self.visual_map = VisualOdometryMap()
        self.depth = DepthChecker()
        self.depth.start()

        self._frame_count = 0
        print("[Robot] Ready | Camera-only free-space controller")
        print(f"[Robot] Calibrating floor for {STARTUP_FRAMES} frames...")
        print(f"[Map] Saving local obstacle memory to {self.visual_map.memory_path}")

    def _render_bev_view(self, perception: PerceptionState, size: int = 220) -> np.ndarray:
        if perception.bev_obstacle is None or perception.bev_free is None:
            return np.zeros((size, size, 3), dtype=np.uint8)

        bev_occ = perception.bev_obstacle
        clearance = perception.clearance_profile if perception.clearance_profile is not None else np.zeros(
            bev_occ.shape[1], dtype=np.float32
        )
        bev_h, bev_w = bev_occ.shape
        bev = np.zeros((bev_h, bev_w, 3), dtype=np.uint8)
        bev[:, :] = (20, 30, 20)
        bev[perception.bev_free > 0] = (25, 90, 25)
        bev[bev_occ > 0] = (0, 0, 220)

        cx = bev_w // 2
        cv2.line(bev, (cx, bev_h - 1), (cx, 0), (200, 200, 0), 1)

        if perception.best_gap is not None:
            gap = perception.best_gap
            cv2.rectangle(bev, (gap.start, 0), (gap.end, bev_h - 1), (255, 180, 0), 2)
            cv2.line(
                bev,
                (cx, bev_h - 1),
                (int(gap.center_x), max(0, bev_h - int(gap.clearance_px))),
                (255, 180, 0),
                2,
            )

        if perception.center_gap is not None:
            gap = perception.center_gap
            cv2.rectangle(bev, (gap.start, 0), (gap.end, bev_h - 1), (0, 200, 255), 1)

        if clearance.size == bev_w:
            pts = []
            for x, value in enumerate(clearance):
                y = int(np.clip(bev_h - 1 - value, 0, bev_h - 1))
                pts.append([x, y])
            if len(pts) > 1:
                cv2.polylines(bev, [np.array(pts, dtype=np.int32)], False, (255, 255, 255), 1)

        cv2.putText(
            bev,
            f"clr:{perception.center_clearance_norm:.2f} conf:{perception.confidence:.2f}",
            (6, 16),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
        )
        return cv2.resize(bev, (size, size), interpolation=cv2.INTER_NEAREST)

    def _render_flow_panel(self, perception: PerceptionState, width: int = 220, height: int = 100) -> np.ndarray:
        panel = np.zeros((height, width, 3), dtype=np.uint8)
        panel[:, :] = (18, 18, 18)

        flow = perception.flow
        labels = [
            ("L", flow.left_mag),
            ("C", flow.center_mag),
            ("R", flow.right_mag),
            ("Lm", flow.looming),
        ]
        max_value = max(2.0, *(value for _, value in labels))
        bar_width = width // (len(labels) * 2)

        for idx, (label, value) in enumerate(labels):
            x = 18 + idx * bar_width * 2
            filled = int((height - 34) * min(value / max_value, 1.0))
            color = (0, 180, 255) if label == "Lm" else (0, 220, 120)
            cv2.rectangle(panel, (x, height - 18 - filled), (x + bar_width, height - 18), color, -1)
            cv2.rectangle(panel, (x, 12), (x + bar_width, height - 18), (70, 70, 70), 1)
            cv2.putText(panel, label, (x, height - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)

        hazard_color = (0, 220, 120) if flow.hazard < 0.35 else (0, 200, 255) if flow.hazard < 0.70 else (0, 0, 255)
        cv2.putText(
            panel,
            f"Hazard {flow.hazard:.2f}",
            (width - 110, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            hazard_color,
            1,
        )
        cv2.rectangle(panel, (width - 110, 28), (width - 16, 42), (80, 80, 80), 1)
        cv2.rectangle(panel, (width - 110, 28), (width - 110 + int(94 * flow.hazard), 42), hazard_color, -1)
        depth = perception.depth
        if depth.ready:
            score_color = (0, 220, 120) if depth.center_score < DepthChecker.warn_threshold else (0, 200, 255) if depth.center_score < DepthChecker.wall_threshold else (0, 0, 255)
            cv2.putText(
                panel,
                f"Depth L:{depth.scores[0]:.2f} C:{depth.scores[1]:.2f} R:{depth.scores[2]:.2f}",
                (8, height - 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.36,
                score_color,
                1,
            )
        else:
            cv2.putText(
                panel,
                "Depth OFF",
                (8, height - 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (110, 110, 110),
                1,
            )
        return panel

    def _render_map_panel(self, width: int = 220, height: int = 110) -> np.ndarray:
        visual_map = self.visual_map.render(size=min(width, height))
        panel = np.zeros((height, width, 3), dtype=np.uint8)
        panel[:, :] = (18, 18, 18)
        y0 = max((height - visual_map.shape[0]) // 2, 0)
        x0 = max((width - visual_map.shape[1]) // 2, 0)
        panel[y0:y0 + visual_map.shape[0], x0:x0 + visual_map.shape[1]] = visual_map
        cv2.putText(panel, "Obstacle Map", (8, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
        return panel

    def _render_perception_panel(self, perception: PerceptionState) -> np.ndarray:
        bev = cv2.resize(self._render_bev_view(perception, size=220), (320, 220), interpolation=cv2.INTER_NEAREST)
        flow_panel = self._render_flow_panel(perception, width=160, height=110)
        map_panel = self._render_map_panel(width=160, height=110)
        panel = np.zeros((340, 320, 3), dtype=np.uint8)
        panel[:, :] = (12, 12, 12)
        panel[0:220, :, :] = bev
        panel[230:340, 0:160, :] = flow_panel
        panel[230:340, 160:320, :] = map_panel
        cv2.putText(panel, "BEV Free Space", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
        cv2.putText(
            panel,
            perception.note,
            (10, 238),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (220, 220, 220),
            1,
        )
        return panel

    def _draw_debug(
        self,
        frame: np.ndarray,
        perception: PerceptionState,
        direction: str,
        speed_scale: float,
    ) -> np.ndarray:
        debug = frame.copy()
        h, w = debug.shape[:2]

        if perception.floor_mask is not None:
            floor_full = cv2.resize(perception.floor_mask, (w, h), interpolation=cv2.INTER_NEAREST)
            obstacle_full = cv2.resize(perception.obstacle_mask, (w, h), interpolation=cv2.INTER_NEAREST)

            floor_overlay = np.zeros_like(debug)
            floor_overlay[:, :, 1] = floor_full
            debug = cv2.addWeighted(debug, 1.0, floor_overlay, 0.18, 0)

            obstacle_overlay = np.zeros_like(debug)
            obstacle_overlay[:, :, 2] = obstacle_full
            debug = cv2.addWeighted(debug, 1.0, obstacle_overlay, 0.28, 0)

        if perception.warp_src is not None and perception.process_frame is not None:
            sx = w / perception.process_frame.shape[1]
            sy = h / perception.process_frame.shape[0]
            pts = np.array(
                [[int(x * sx), int(y * sy)] for x, y in perception.warp_src],
                dtype=np.int32,
            )
            cv2.polylines(debug, [pts], True, (0, 255, 255), 2)

        roi_y = int(perception.roi_top * h / max(perception.process_frame.shape[0], 1))
        cv2.line(debug, (0, roi_y), (w, roi_y), (0, 180, 220), 1)

        if perception.best_gap is not None and perception.bev_obstacle is not None:
            bev_w = perception.bev_obstacle.shape[1]
            gap = perception.best_gap
            target_x = int(((gap.center_x / max(bev_w - 1, 1)) - 0.5) * w * 0.75 + w / 2)
            cv2.arrowedLine(debug, (w // 2, h - 18), (target_x, max(roi_y + 20, h - 120)), (255, 180, 0), 3)

        map_thumb = self.visual_map.render(size=170)
        flow_thumb = self._render_flow_panel(perception, width=170, height=90)
        debug[8:178, w - 178:w - 8] = map_thumb
        debug[h - 98:h - 8, w - 178:w - 8] = flow_thumb
        cv2.rectangle(debug, (w - 179, 7), (w - 7, 179), (0, 255, 255), 1)
        cv2.rectangle(debug, (w - 179, h - 99), (w - 7, h - 7), (255, 180, 0), 1)
        cv2.putText(debug, "OBS MAP", (w - 168, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)

        dir_colors = {
            "STOP": (180, 180, 180),
            "FORWARD": (0, 255, 0),
            "DRIFT_LEFT": (80, 255, 160),
            "DRIFT_RIGHT": (80, 255, 160),
            "TURN_LEFT": (0, 255, 255),
            "TURN_RIGHT": (255, 0, 255),
            "REVERSE_LEFT": (0, 120, 255),
            "REVERSE_RIGHT": (120, 0, 255),
        }
        color = dir_colors.get(direction, (255, 255, 255))
        cv2.putText(debug, direction, (12, h - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.putText(
            debug,
            f"spd:{speed_scale:.2f} conf:{perception.confidence:.2f} clr:{perception.center_clearance_norm:.2f} depthC:{perception.depth.center_score:.2f}",
            (12, h - 48),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (220, 220, 220),
            1,
        )
        cv2.putText(
            debug,
            f"flow:{perception.flow.hazard:.2f} floor:{perception.floor_coverage:.2f} fd:{perception.center_floor_extent_norm:.2f} fp:{perception.floor_profile_count} note:{perception.note}",
            (12, h - 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (220, 220, 220),
            1,
        )
        cv2.putText(
            debug,
            f"pwm L:{self.motors.current_left:+d} R:{self.motors.current_right:+d}",
            (12, h - 92),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.50,
            (220, 220, 220),
            1,
        )
        return debug

    def _control_loop(self):
        global debug_frame, perception_frame

        frame_rgb = self.camera.capture_array()
        frame = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        self._frame_count += 1

        self.depth.update_frame(frame)
        perception = self.perception.analyze(frame)
        perception.depth = self.depth.snapshot()

        if self._frame_count <= STARTUP_FRAMES:
            direction = "STOP"
            speed_scale = 0.0
            self.motors.stop()
        else:
            direction = self.controller.decide(perception)
            speed_scale = self.controller.speed_scale
            left_pwm, right_pwm = direction_to_pwm(direction, speed_scale)
            self.motors.drive(left_pwm, right_pwm)

        self.visual_map.update(frame, direction, speed_scale, perception)
        debug = self._draw_debug(frame, perception, direction, speed_scale)
        panel = self._render_perception_panel(perception)

        with frame_lock:
            debug_frame = debug
            perception_frame = panel

        if direction != "FORWARD":
            gap_text = "none"
            if perception.best_gap is not None:
                gap_text = (
                    f"{perception.best_gap.offset_norm:+.2f}/"
                    f"{perception.best_gap.clearance_norm:.2f}"
                )
            print(
                f"[{direction}] conf:{perception.confidence:.2f} "
                f"clr:{perception.center_clearance_norm:.2f} "
                f"haz:{perception.flow.hazard:.2f} "
                f"depthC:{perception.depth.center_score:.2f} "
                f"gap:{gap_text} note:{perception.note} "
                f"ctrl:{self.controller.reason}"
            )

    def run(self):
        print("[Robot] Running - Ctrl+C to stop")
        try:
            while True:
                self._control_loop()
                time.sleep(CONTROL_INTERVAL)
        except KeyboardInterrupt:
            print("\n[Robot] Stopping...")
        finally:
            self.visual_map.save_snapshot(force=True)
            self.depth.stop()
            self.motors.cleanup()
            self.camera.stop()
            print("[Robot] Stopped cleanly.")


# =========================================================
# WEB STREAMING
# =========================================================
def _gen_frames():
    global debug_frame
    while True:
        with frame_lock:
            frame = None if debug_frame is None else debug_frame.copy()
        if frame is None:
            time.sleep(0.05)
            continue
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 72])
        if ok:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + buf.tobytes()
                + b"\r\n"
            )
        time.sleep(0.05)


def _gen_perception():
    global perception_frame
    while True:
        with frame_lock:
            frame = None if perception_frame is None else perception_frame.copy()
        if frame is None:
            time.sleep(0.05)
            continue
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if ok:
            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + buf.tobytes()
                + b"\r\n"
            )
        time.sleep(0.10)


@app.route("/")
def index():
    return """<html><head><title>Robot - Camera Free Space</title></head>
    <body style="background:#111;text-align:center;padding:20px;font-family:sans-serif">
    <h2 style="color:#0f0">Collision Avoidance Robot</h2>
    <p style="color:#0ff">OpenCV free-space detection + optical flow + optional MiDaS depth veto</p>
    <div style="display:flex;justify-content:center;gap:15px;flex-wrap:wrap">
      <div>
        <h3 style="color:#0f0">Camera View</h3>
        <img src="/video_feed" style="max-width:640px;border:2px solid #0f0">
      </div>
      <div>
        <h3 style="color:#0ff">Perception View</h3>
        <img src="/map_feed" style="width:320px;height:340px;border:2px solid #0ff">
        <p style="color:#888;font-size:11px">
          Top: BEV free space. Bottom: optical-flow hazard and a saved local obstacle-memory map.</p>
      </div>
    </div>
    </body></html>"""


@app.route("/video_feed")
def video_feed():
    return Response(_gen_frames(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/map_feed")
def map_feed():
    return Response(_gen_perception(), mimetype="multipart/x-mixed-replace; boundary=frame")


def _run_web():
    app.run(host="0.0.0.0", port=5000, threaded=True, use_reloader=False)


# =========================================================
# ENTRY POINT
# =========================================================
def main():
    web = threading.Thread(target=_run_web, daemon=True)
    web.start()
    print("[Web] Camera + perception at http://<PI_IP>:5000")
    robot = CollisionAvoidanceRobot()
    robot.run()


if __name__ == "__main__":
    main()
