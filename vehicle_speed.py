#!/usr/bin/env python3
"""Vehicle detection, tracking and ground-speed estimation from a fixed camera.

Pipeline
    YOLO + ByteTrack  -> ground contact point of every vehicle (bottom-centre of its box)
    homography        -> image pixels -> road plane in metres (one homography per road zone)
    least-squares fit -> velocity over a sliding time window
    outputs           -> annotated video + per-vehicle CSV log

Usage
    python vehicle_speed.py --source clip.mp4 --calibration my_camera.json --device 0
    python vehicle_speed.py --source clip.mp4 --calibration my_camera.json --show-zones --max-frames 300

The calibration (zone corners, lane width, visible length) belongs to ONE camera position. Without
--calibration a built-in example is used and a warning is printed; see README.md for how to
calibrate your own camera.

Requires: Python >= 3.10, numpy, opencv-python and (for the real detector) ultralytics.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
import time
from collections import Counter, deque
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable, Deque, Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

log = logging.getLogger("vehicle_speed")

# COCO class ids understood by the stock YOLO weights.
VEHICLE_CLASSES: Dict[int, str] = {2: "Car", 3: "Motorcycle", 5: "Bus", 7: "Truck"}

# BGR colours.
GREEN = (0, 220, 0)
AMBER = (0, 200, 255)
RED = (0, 50, 255)
GRAY = (180, 180, 180)
ZONE_COLORS = ((255, 160, 0), (200, 0, 200), (0, 200, 200))


# ================================================================================ calibration
class CalibrationError(ValueError):
    """The calibration (built-in or loaded from a file) is unusable."""


@dataclass(frozen=True)
class ZoneSpec:
    """A rectangular stretch of road, described by its four corners in the image."""

    name: str
    lanes: int
    # Order: far-left, far-right, near-right, near-left (as seen in the image).
    corners: Tuple[Tuple[float, float], ...]


@dataclass(frozen=True)
class Calibration:
    """Where the road is in the image and how large it is in the real world.

    The corner pixels refer to a frame of ``reference_size`` and are rescaled automatically
    when the video has another resolution.
    """

    reference_size: Tuple[int, int]
    lane_width_m: float
    # Ground distance between the far edge and the near edge of every zone polygon. This is the
    # single biggest accuracy lever: a 10 % error here is a 10 % error in every speed.
    visible_length_m: float
    zones: Tuple[ZoneSpec, ...]
    description: str = ""

    def __post_init__(self) -> None:
        if len(self.reference_size) != 2 or min(self.reference_size) <= 0:
            raise CalibrationError("reference_size must be two positive integers (width, height)")
        if not (self.lane_width_m > 0 and self.visible_length_m > 0):
            raise CalibrationError("lane_width_m and visible_length_m must be positive")
        if not self.zones:
            raise CalibrationError("at least one zone is required")
        names = [zone.name for zone in self.zones]
        if not all(names) or len(set(names)) != len(names):
            raise CalibrationError("zone names must be non-empty and unique")
        for zone in self.zones:
            if zone.lanes < 1:
                raise CalibrationError(f"zone '{zone.name}': lanes must be at least 1")
            pts = np.array(zone.corners, dtype=np.float32)
            if pts.shape != (4, 2) or not np.isfinite(pts).all():
                raise CalibrationError(f"zone '{zone.name}': exactly four finite (x, y) corners are required")
            if cv2.contourArea(pts) < 1.0 or not cv2.isContourConvex(pts.reshape(-1, 1, 2)):
                raise CalibrationError(
                    f"zone '{zone.name}': the corners must form a convex quadrilateral, listed in "
                    "the order far-left, far-right, near-right, near-left")


# Example calibration, measured for the author's camera. It is only meaningful for that camera.
DEFAULT_CALIBRATION = Calibration(
    reference_size=(1920, 1080),
    lane_width_m=3.75,
    visible_length_m=70.0,
    zones=(
        # Traffic toward the camera.
        ZoneSpec("left", lanes=5, corners=((155, 415), (600, 395), (845, 1079), (0, 1079))),
        # Traffic going into the tunnel.
        ZoneSpec("right", lanes=3, corners=((845, 395), (1140, 395), (1220, 1079), (900, 1079))),
    ),
    description="Built-in example: 1920x1080 camera over a road with 5 lanes toward the camera "
                "(left) and 3 lanes going into a tunnel (right)",
)


def calibration_to_dict(calibration: Calibration) -> dict:
    """The JSON-serialisable form of a calibration (inverse of load_calibration)."""
    return {
        "description": calibration.description,
        "reference_size": list(calibration.reference_size),
        "lane_width_m": calibration.lane_width_m,
        "visible_length_m": calibration.visible_length_m,
        "zones": [{"name": z.name, "lanes": z.lanes, "corners": [list(c) for c in z.corners]}
                  for z in calibration.zones],
    }


def load_calibration(path: str) -> Calibration:
    """Read a calibration JSON file (format: calibration.example.json and README.md)."""
    file = Path(path)
    if not file.is_file():
        raise FileNotFoundError(f"Calibration file '{file}' not found.")
    try:
        data = json.loads(file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:                 # JSONDecodeError is a ValueError
        raise CalibrationError(f"'{file}' is not valid JSON: {exc}") from exc
    try:
        ref_w, ref_h = data["reference_size"]
        zones = []
        for entry in data["zones"]:
            lanes = entry["lanes"]
            if isinstance(lanes, bool) or not isinstance(lanes, int):
                raise CalibrationError(f"zone '{entry['name']}': lanes must be a whole number")
            zones.append(ZoneSpec(name=str(entry["name"]), lanes=lanes,
                                  corners=tuple((float(x), float(y)) for x, y in entry["corners"])))
        return Calibration(reference_size=(int(ref_w), int(ref_h)),
                           lane_width_m=float(data["lane_width_m"]),
                           visible_length_m=float(data["visible_length_m"]),
                           zones=tuple(zones), description=str(data.get("description", "")))
    except CalibrationError as exc:
        raise CalibrationError(f"{file}: {exc}") from exc
    except (KeyError, TypeError, ValueError) as exc:
        raise CalibrationError(f"{file}: missing or malformed entry ({exc!r})") from exc


# ================================================================================ configuration
@dataclass(frozen=True)
class Config:
    """Every tunable in one place. The common ones can also be set on the command line (--help)."""

    # --- input / output
    video_in: str = "video.mp4"
    video_out: str = "output_speed.mp4"
    log_csv: str = "speed_log.csv"
    codec: str = "mp4v"
    calibration_path: Optional[str] = None   # JSON file; None = built-in example (see README)
    max_frames: int = 0            # 0 = whole video
    show_zones: bool = False       # overlay the calibration polygons (debugging aid)

    # --- detection / tracking
    model_path: str = "yolo26m.pt"
    device: Optional[str] = None   # None = let Ultralytics choose ("cpu", "0", "mps", ...)
    tracker: str = "bytetrack.yaml"
    imgsz: int = 1280              # larger input -> better detection of distant vehicles
    conf: float = 0.45             # detections below this never reach ByteTrack's low-score
    #                                matching stage; lower it (~0.25-0.30) if IDs fragment
    iou: float = 0.50              # NMS overlap threshold: lower = more aggressive removal of
    #                                overlapping boxes (it does not "tighten" boxes)

    # --- speed estimation
    min_track_frames: int = 8      # samples needed before a speed is shown on screen
    min_stats_samples: int = 13    # samples needed before an estimate enters the CSV statistics
    #                                (short windows are noisy; the log is held to a stricter bar)
    window_frames: int = 25        # sliding window length used for the velocity fit
    max_plausible_kph: float = 200.0   # estimates above this are treated as outliers
    stationary_kph: float = 2.0    # estimates below this are reported as exactly 0 km/h
    speed_hold_s: float = 0.5      # keep showing the last good speed for this long if no new one
    max_gap_s: float = 1.0         # a longer break in observations restarts the history
    zone_margin_frac: float = 0.03  # tolerance outside a zone polygon, as a fraction of width
    border_margin_px: float = 3.0  # boxes touching the left/right/bottom border are truncated

    # --- display
    green_below_kph: float = 60.0
    amber_below_kph: float = 100.0

    def __post_init__(self) -> None:
        if self.window_frames < 2:
            raise ValueError("window_frames must be at least 2")
        if not 2 <= self.min_track_frames <= self.window_frames + 1:
            raise ValueError("min_track_frames must be between 2 and window_frames + 1")
        if not self.min_track_frames <= self.min_stats_samples <= self.window_frames + 1:
            raise ValueError("min_stats_samples must be between min_track_frames "
                             "and window_frames + 1")
        if not 0 <= self.stationary_kph < self.max_plausible_kph:
            raise ValueError("need 0 <= stationary_kph < max_plausible_kph")
        if not 0 < self.green_below_kph < self.amber_below_kph:
            raise ValueError("need 0 < green_below_kph < amber_below_kph")
        if self.speed_hold_s < 0 or self.max_gap_s <= 0:
            raise ValueError("speed_hold_s must be >= 0 and max_gap_s must be > 0")


# ================================================================================ geometry
@dataclass(frozen=True)
class GroundPoint:
    """A position on the road plane of one zone, in metres."""

    zone: str
    x_m: float
    y_m: float


class Zone:
    """One road zone: a polygon in the image plus the homography onto the road plane."""

    def __init__(self, spec: ZoneSpec, frame_size: Tuple[int, int], calibration: Calibration):
        frame_w, frame_h = frame_size
        ref_w, ref_h = calibration.reference_size
        scale = np.array([frame_w / ref_w, frame_h / ref_h], dtype=np.float32)
        self.name = spec.name
        self.polygon = np.array(spec.corners, dtype=np.float32) * scale
        width_m = spec.lanes * calibration.lane_width_m
        length_m = calibration.visible_length_m
        road = np.array([[0, 0], [width_m, 0], [width_m, length_m], [0, length_m]],
                        dtype=np.float32)
        self.homography = cv2.getPerspectiveTransform(self.polygon, road)
        self._contour = self.polygon.reshape(-1, 1, 2)

    def signed_distance(self, x: float, y: float) -> float:
        """Pixels from the polygon edge: positive inside, negative outside."""
        return float(cv2.pointPolygonTest(self._contour, (float(x), float(y)), True))

    def to_road(self, x: float, y: float) -> Tuple[float, float]:
        """Image pixel -> road-plane coordinates in metres."""
        pt = np.array([[[x, y]]], dtype=np.float32)
        out = cv2.perspectiveTransform(pt, self.homography)[0, 0]
        return float(out[0]), float(out[1])


class ZoneSet:
    """Assigns an image point to the zone it belongs to."""

    def __init__(self, zones: Sequence[Zone], margin_px: float):
        self.zones: Tuple[Zone, ...] = tuple(zones)
        self.margin_px = margin_px

    @classmethod
    def from_calibration(cls, calibration: Calibration, frame_size: Tuple[int, int],
                         margin_frac: float) -> "ZoneSet":
        zones = [Zone(spec, frame_size, calibration) for spec in calibration.zones]
        return cls(zones, margin_frac * frame_size[0])

    def locate(self, x: float, y: float) -> Optional[GroundPoint]:
        """Pick the zone containing (x, y), or the nearest one within the margin.

        Returns None for points outside the calibrated area: extrapolating a homography far
        beyond its four reference points gives meaningless distances.
        """
        best_zone: Optional[Zone] = None
        best_dist = -math.inf
        for zone in self.zones:
            dist = zone.signed_distance(x, y)
            if dist > best_dist:
                best_zone, best_dist = zone, dist
        if best_zone is None or best_dist < -self.margin_px:
            return None
        x_m, y_m = best_zone.to_road(x, y)
        return GroundPoint(best_zone.name, x_m, y_m)


def touches_border(box: Sequence[float], width: int, height: int, margin: float) -> bool:
    """True if the box is cut off by the left, right or bottom frame edge.

    A truncated box no longer marks where the tyres touch the road, so it must not be used
    as a position sample.
    """
    x1, _, x2, y2 = box
    return x1 <= margin or x2 >= width - margin or y2 >= height - margin


# ================================================================================ speed estimation
class TrackState:
    """Everything remembered about one tracked vehicle."""

    def __init__(self, window_frames: int):
        self.samples: Deque[Tuple[int, float, float]] = deque(maxlen=window_frames + 1)
        self.zone: Optional[str] = None
        self.frames_seen = 0
        self.last_seen = 0
        self.class_votes: Counter = Counter()
        self.speed_kph: Optional[float] = None
        self.speed_frame = 0
        # Statistics over validated estimates only.
        self.sum_kph = 0.0
        self.count_kph = 0
        self.max_kph = 0.0


class SpeedEstimator:
    """Turns per-frame ground positions into smoothed, validated speeds."""

    def __init__(self, cfg: Config, fps: float):
        self._cfg = cfg
        self._fps = fps
        self._min_samples = max(2, cfg.min_track_frames)
        self._min_stats_samples = max(self._min_samples, cfg.min_stats_samples)
        self._hold_frames = max(1, round(cfg.speed_hold_s * fps))
        self._max_gap_frames = max(2, round(cfg.max_gap_s * fps))
        self._tracks: Dict[int, TrackState] = {}

    # ---- public API
    def update(self, track_id: int, class_id: int, frame_idx: int,
               ground: Optional[GroundPoint]) -> Optional[float]:
        """Register one observation and return the speed to display (km/h) or None."""
        state = self._tracks.get(track_id)
        if state is None:
            state = self._tracks[track_id] = TrackState(self._cfg.window_frames)
        state.frames_seen += 1
        state.last_seen = frame_idx
        state.class_votes[class_id] += 1

        if ground is not None:
            self._add_sample(state, frame_idx, ground)
        return self.speed(track_id, frame_idx)

    def speed(self, track_id: int, frame_idx: int) -> Optional[float]:
        """Latest validated speed, kept for a short time when no fresh estimate exists."""
        state = self._tracks.get(track_id)
        if state is None or state.speed_kph is None:
            return None
        if frame_idx - state.speed_frame > self._hold_frames:
            return None
        return state.speed_kph

    def class_name(self, track_id: int) -> str:
        """Majority class over the whole track, so the label does not flicker."""
        state = self._tracks.get(track_id)
        if state is None or not state.class_votes:
            return "Vehicle"
        class_id = state.class_votes.most_common(1)[0][0]
        return VEHICLE_CLASSES.get(class_id, "Vehicle")

    def prune(self, frame_idx: int) -> None:
        """Free the sample buffers of tracks that disappeared (statistics are kept)."""
        stale_after = 10 * self._max_gap_frames
        for state in self._tracks.values():
            if state.samples and frame_idx - state.last_seen > stale_after:
                state.samples.clear()

    def summary_rows(self) -> List[Tuple[int, str, int, float, float]]:
        """(track_id, class, frames_tracked, avg_kph, max_kph) for every vehicle that has at
        least one estimate meeting the statistics gate (min_stats_samples)."""
        rows = []
        for track_id in sorted(self._tracks):
            state = self._tracks[track_id]
            if state.count_kph == 0:
                continue
            rows.append((track_id, self.class_name(track_id), state.frames_seen,
                         state.sum_kph / state.count_kph, state.max_kph))
        return rows

    # ---- internals
    def _add_sample(self, state: TrackState, frame_idx: int, ground: GroundPoint) -> None:
        # Positions from different zones live in different coordinate frames, and positions
        # separated by a long gap cannot be bridged: start the history again in both cases.
        gap_too_long = bool(state.samples) and frame_idx - state.samples[-1][0] > self._max_gap_frames
        if state.zone != ground.zone or gap_too_long:
            state.samples.clear()
        state.zone = ground.zone

        sample = (frame_idx, ground.x_m, ground.y_m)
        window = list(state.samples)[-self._cfg.window_frames:] + [sample]
        raw_kph = self._fit_speed_kph(window) if len(window) >= self._min_samples else None
        if raw_kph is not None and raw_kph > self._cfg.max_plausible_kph:
            return                                  # implausible position (e.g. an ID swap):
        #                                             ignore it and keep the previous speed
        state.samples.append(sample)
        if raw_kph is None:
            return                                  # warm-up: too noisy to show
        kph = 0.0 if raw_kph < self._cfg.stationary_kph else raw_kph
        state.speed_kph, state.speed_frame = kph, frame_idx
        if len(window) >= self._min_stats_samples:
            state.sum_kph += kph
            state.count_kph += 1
            state.max_kph = max(state.max_kph, kph)

    def _fit_speed_kph(self, samples: Sequence[Tuple[int, float, float]]) -> Optional[float]:
        """Speed from a least-squares line through (time, position); uses every sample."""
        n = len(samples)
        t = np.fromiter((s[0] for s in samples), dtype=np.float64, count=n) / self._fps
        x = np.fromiter((s[1] for s in samples), dtype=np.float64, count=n)
        y = np.fromiter((s[2] for s in samples), dtype=np.float64, count=n)
        t -= t.mean()
        denom = float(np.dot(t, t))
        if denom <= 0.0:
            return None
        vx = float(np.dot(t, x)) / denom            # t is centred, so this is the LSQ slope
        vy = float(np.dot(t, y)) / denom
        return math.hypot(vx, vy) * 3.6


# ================================================================================ rendering
def speed_color(kph: float, green_below: float, amber_below: float) -> Tuple[int, int, int]:
    if kph < green_below:
        return GREEN
    if kph < amber_below:
        return AMBER
    return RED


def legend_entries(green_below: float, amber_below: float) -> List[Tuple[str, Tuple[int, int, int]]]:
    """Legend text derived from the thresholds, so the two can never disagree."""
    return [
        (f"< {green_below:g} km/h", GREEN),
        (f"{green_below:g}-{amber_below:g} km/h", AMBER),
        (f"{amber_below:g}+ km/h", RED),
    ]


Rect = Tuple[int, int, int, int]


def _overlaps(a: Rect, b: Rect) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


class Renderer:
    """Draws boxes, labels, the legend and the optional calibration overlay.

    Sizes scale with the frame height (1080 px = 1.0) so the output looks the same at any
    resolution.
    """

    _FONT = cv2.FONT_HERSHEY_DUPLEX
    _MAX_NUDGES = 3

    def __init__(self, cfg: Config, width: int, height: int):
        self._cfg = cfg
        self._w, self._h = width, height
        ui = height / 1080.0
        self._ui = ui
        self._pad = max(2, round(4 * ui))
        self._thickness = max(1, round(2 * ui))
        self._font_scale = 0.6 * ui
        self._placed: List[Rect] = []

    @property
    def placed_rects(self) -> List[Rect]:
        """Label rectangles drawn since begin_frame() (used by tests)."""
        return list(self._placed)

    def begin_frame(self) -> None:
        self._placed.clear()

    def draw_box(self, frame: np.ndarray, box: Sequence[float], color: Tuple[int, int, int],
                 kph: Optional[float]) -> None:
        """Bounding box plus, when a speed is known, a bar showing it relative to the top band."""
        x1, y1, x2, y2 = box
        cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, self._thickness)
        if kph is not None:
            frac = min(kph / self._cfg.amber_below_kph, 1.0)
            bar_y = int(y2 + 4 * self._ui)
            bar_h = max(2, round(5 * self._ui))
            cv2.rectangle(frame, (int(x1), bar_y), (int(x1 + (x2 - x1) * frac), bar_y + bar_h),
                          color, -1)

    def draw_label(self, frame: np.ndarray, box: Sequence[float], text: str,
                   color: Tuple[int, int, int]) -> None:
        """Label above the box. Call after all boxes are drawn so no box line crosses a label;
        call nearest vehicles first so they win when labels compete for space."""
        pad = self._pad
        x, y = int(box[0]), int(box[1] - 6 * self._ui)
        (tw, th), baseline = cv2.getTextSize(text, self._FONT, self._font_scale, self._thickness)
        x = min(max(x, pad), max(pad, self._w - tw - pad))        # keep the label on screen
        step = th + baseline + 2 * pad + 2

        def rect_at(yy: int) -> Rect:
            return (x - pad, yy - th - pad, x + tw + pad, yy + baseline + pad)

        # Prefer the requested spot; otherwise nudge upward to avoid other labels.
        y = min(max(y, th + pad), self._h - baseline - pad)
        chosen = y
        for k in range(self._MAX_NUDGES + 1):
            cand = y - k * step
            rect = rect_at(cand)
            if rect[1] < 0:
                break
            if not any(_overlaps(rect, other) for other in self._placed):
                chosen = cand
                break
        rect = rect_at(chosen)
        self._placed.append(rect)
        cv2.rectangle(frame, (rect[0], rect[1]), (rect[2], rect[3]), (20, 20, 20), -1)
        cv2.putText(frame, text, (x, chosen), self._FONT, self._font_scale, color,
                    self._thickness, cv2.LINE_AA)

    def legend_layout(self) -> List[Tuple[str, Tuple[int, int, int], Rect, Tuple[int, int]]]:
        """(text, colour, swatch rectangle, text origin) for each legend row."""
        ui = self._ui
        rows = []
        for i, (text, color) in enumerate(legend_entries(self._cfg.green_below_kph,
                                                         self._cfg.amber_below_kph)):
            y = int(self._h - (80 - i * 26) * ui)
            swatch = (int(12 * ui), int(y - 14 * ui), int(32 * ui), int(y + 4 * ui))
            rows.append((text, color, swatch, (int(38 * ui), y)))
        return rows

    def draw_legend(self, frame: np.ndarray) -> None:
        for text, color, (x1, y1, x2, y2), origin in self.legend_layout():
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, -1)
            cv2.putText(frame, text, origin, self._FONT, 0.55 * self._ui, (230, 230, 230),
                        1, cv2.LINE_AA)

    def draw_zones(self, frame: np.ndarray, zones: ZoneSet) -> None:
        overlay = frame.copy()
        for i, zone in enumerate(zones.zones):
            pts = np.round(zone.polygon).astype(np.int32).reshape(-1, 1, 2)
            cv2.fillPoly(overlay, [pts], ZONE_COLORS[i % len(ZONE_COLORS)])
        cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, dst=frame)
        for i, zone in enumerate(zones.zones):
            color = ZONE_COLORS[i % len(ZONE_COLORS)]
            pts = np.round(zone.polygon).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(frame, [pts], True, color, self._thickness)
            for number, (px, py) in enumerate(pts.reshape(-1, 2), start=1):   # 1 = far-left ...
                cv2.circle(frame, (int(px), int(py)), max(4, round(7 * self._ui)), color, -1)
                cv2.putText(frame, str(number), (int(px) + 10, int(py) - 10), self._FONT,
                            self._font_scale, (255, 255, 255), self._thickness, cv2.LINE_AA)
            cv2.putText(frame, zone.name, (int(pts[0, 0, 0]) + 10, int(pts[0, 0, 1]) + 30),
                        self._FONT, self._font_scale, (255, 255, 255), self._thickness,
                        cv2.LINE_AA)


# ================================================================================ detection
@dataclass(frozen=True)
class Detection:
    track_id: int
    class_id: int
    confidence: float
    box: Tuple[float, float, float, float]       # x1, y1, x2, y2 in pixels


Detector = Callable[[np.ndarray], List[Detection]]


class YoloByteTrack:
    """Ultralytics YOLO with ByteTrack, restricted to vehicle classes."""

    def __init__(self, cfg: Config):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("The 'ultralytics' package is required: pip install ultralytics") from exc
        self._model = YOLO(cfg.model_path)
        log.info("Model loaded: %s", cfg.model_path)
        self._kwargs = dict(persist=True, tracker=cfg.tracker, classes=list(VEHICLE_CLASSES),
                            imgsz=cfg.imgsz, conf=cfg.conf, iou=cfg.iou, verbose=False)
        if cfg.device:
            self._kwargs["device"] = cfg.device

    def __call__(self, frame: np.ndarray) -> List[Detection]:
        boxes = self._model.track(frame, **self._kwargs)[0].boxes
        if boxes is None or boxes.id is None:
            return []
        xyxy = boxes.xyxy.cpu().numpy()
        ids = boxes.id.int().cpu().tolist()
        classes = boxes.cls.int().cpu().tolist()
        confs = boxes.conf.cpu().tolist()
        return [Detection(i, c, s, tuple(float(v) for v in b))
                for b, i, c, s in zip(xyxy, ids, classes, confs)]


# ================================================================================ pipeline
def _sane_fps(value: float) -> float:
    if not (1.0 <= value <= 240.0):
        log.warning("Video reports an unusable frame rate (%s); assuming 30 fps.", value)
        return 30.0
    return float(value)


def _iter_frames(cap: "cv2.VideoCapture", first: np.ndarray) -> Iterator[np.ndarray]:
    yield first
    while True:
        ok, frame = cap.read()
        if not ok:
            return
        yield frame


def _open_writer(cfg: Config, fps: float, size: Tuple[int, int]) -> "cv2.VideoWriter":
    writer = cv2.VideoWriter(cfg.video_out, cv2.VideoWriter_fourcc(*cfg.codec), fps, size)
    if not writer.isOpened():
        raise RuntimeError(f"Cannot write '{cfg.video_out}' with codec '{cfg.codec}' "
                           f"(try --codec avc1 or another installed codec).")
    return writer


def write_csv(path: str, rows: Sequence[Tuple[int, str, int, float, float]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["track_id", "class", "frames_tracked", "avg_kph", "max_kph"])
        for track_id, cls_name, frames, avg_kph, max_kph in rows:
            writer.writerow([track_id, cls_name, frames, round(avg_kph, 1), round(max_kph, 1)])


def _resolve_calibration(cfg: Config) -> Calibration:
    if cfg.calibration_path:
        calibration = load_calibration(cfg.calibration_path)
        log.info("Calibration: %s (%s)", cfg.calibration_path,
                 calibration.description or "no description")
        return calibration
    log.warning("No --calibration given: using the built-in example, which was measured for one "
                "specific camera. Speeds are only meaningful for that camera (see README.md).")
    return DEFAULT_CALIBRATION


def run(cfg: Config, detector: Optional[Detector] = None) -> int:
    """Process the video. A custom detector can be injected (used by the tests)."""
    calibration = _resolve_calibration(cfg)          # fail fast on a bad calibration file
    src = Path(cfg.video_in)
    if not src.is_file():
        raise FileNotFoundError(f"Cannot open '{src}'. "
                                "Make sure it is in the same folder as this script.")
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open '{src}' (unsupported codec or corrupt file).")

    writer: Optional["cv2.VideoWriter"] = None
    estimator: Optional[SpeedEstimator] = None
    interrupted = False
    started = time.perf_counter()
    processed = 0
    try:
        ok, first = cap.read()
        if not ok:
            raise RuntimeError("The video contains no readable frames.")
        height, width = first.shape[:2]
        fps = _sane_fps(float(cap.get(cv2.CAP_PROP_FPS) or 0.0))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if cfg.max_frames:
            total = min(total, cfg.max_frames) if total > 0 else cfg.max_frames
        log.info("Video: %dx%d @ %.1f fps | %s", width, height, fps,
                 f"{total} frames ({total / fps:.1f} s)" if total > 0 else "unknown length")

        ref_w, ref_h = calibration.reference_size
        if abs(width / height - ref_w / ref_h) / (ref_w / ref_h) > 0.02:
            log.warning("Calibration was measured on %dx%d but this video is %dx%d; "
                        "check the zones with --show-zones.", ref_w, ref_h, width, height)

        zones = ZoneSet.from_calibration(calibration, (width, height), cfg.zone_margin_frac)
        detector = detector or YoloByteTrack(cfg)      # load the model before creating any file
        writer = _open_writer(cfg, fps, (width, height))
        estimator = SpeedEstimator(cfg, fps)
        renderer = Renderer(cfg, width, height)

        log.info("Processing frames...")
        started = time.perf_counter()                  # exclude model loading from the fps figure
        try:
            for frame_idx, frame in enumerate(_iter_frames(cap, first), start=1):
                if cfg.max_frames and frame_idx > cfg.max_frames:
                    break
                renderer.begin_frame()
                # Nearest vehicles first: they get priority when labels compete for space.
                drawn = []
                for det in sorted(detector(frame), key=lambda d: d.box[3], reverse=True):
                    x1, _, x2, y2 = det.box
                    ground = None
                    if not touches_border(det.box, width, height, cfg.border_margin_px):
                        ground = zones.locate(0.5 * (x1 + x2), y2)
                    kph = estimator.update(det.track_id, det.class_id, frame_idx, ground)
                    name = estimator.class_name(det.track_id)
                    if kph is None:
                        text, color = name, GRAY
                    else:
                        text = f"{name} ({kph:.0f} km/h)"
                        color = speed_color(kph, cfg.green_below_kph, cfg.amber_below_kph)
                    drawn.append((det.box, text, color, kph))
                for box, _, color, kph in reversed(drawn):      # far -> near: near boxes on top
                    renderer.draw_box(frame, box, color, kph)
                for box, text, color, _ in drawn:               # labels last, so they stay legible
                    renderer.draw_label(frame, box, text, color)

                renderer.draw_legend(frame)                 # on every frame, detections or not
                if cfg.show_zones:
                    renderer.draw_zones(frame, zones)
                writer.write(frame)
                processed = frame_idx

                if frame_idx % 300 == 0:
                    estimator.prune(frame_idx)
                if frame_idx % 30 == 0:
                    pct = f" ({min(100.0, 100.0 * frame_idx / total):.0f}%)" if total > 0 else ""
                    log.info("  %d/%s frames%s", frame_idx, total if total > 0 else "?", pct)
        except KeyboardInterrupt:
            interrupted = True
            log.warning("Interrupted - saving what has been processed so far.")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if estimator is not None:
            try:
                write_csv(cfg.log_csv, estimator.summary_rows())
                log.info("Speed log saved -> %s", cfg.log_csv)
            except OSError as exc:
                log.error("Could not write %s: %s", cfg.log_csv, exc)

    elapsed = max(time.perf_counter() - started, 1e-9)
    log.info("Done. %d frames in %.1f s (%.1f fps). Output saved -> %s",
             processed, elapsed, processed / elapsed, cfg.video_out)
    return 130 if interrupted else 0


# ================================================================================ command line
def parse_args(argv: Optional[Sequence[str]] = None) -> Config:
    d = Config()
    p = argparse.ArgumentParser(
        description="Estimate vehicle speeds in a fixed-camera video.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--source", default=d.video_in, help="input video")
    p.add_argument("--output", default=d.video_out, help="annotated output video")
    p.add_argument("--csv", default=d.log_csv, help="per-vehicle speed log")
    p.add_argument("--calibration", default=d.calibration_path,
                   help="calibration JSON for your camera (default: built-in example)")
    p.add_argument("--model", default=d.model_path, help="YOLO weights")
    p.add_argument("--device", default=d.device, help="e.g. cpu, 0, mps (default: automatic)")
    p.add_argument("--imgsz", type=int, default=d.imgsz, help="detector input size")
    p.add_argument("--conf", type=float, default=d.conf, help="detection confidence threshold")
    p.add_argument("--iou", type=float, default=d.iou, help="NMS IoU threshold")
    p.add_argument("--codec", default=d.codec, help="FOURCC of the output video")
    p.add_argument("--max-frames", type=int, default=d.max_frames,
                   help="stop after this many frames (0 = all)")
    p.add_argument("--show-zones", action="store_true", help="draw the calibration zones")
    ns = p.parse_args(argv)
    return replace(d, video_in=ns.source, video_out=ns.output, log_csv=ns.csv,
                   calibration_path=ns.calibration, model_path=ns.model, device=ns.device, imgsz=ns.imgsz, conf=ns.conf,
                   iou=ns.iou, codec=ns.codec, max_frames=ns.max_frames,
                   show_zones=ns.show_zones)


def main(argv: Optional[Sequence[str]] = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        return run(parse_args(argv))
    except (FileNotFoundError, RuntimeError, CalibrationError) as exc:
        log.error("Error: %s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
