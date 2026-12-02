"""Tests for vehicle_speed.py (standard-library unittest; pytest collects them too).

    python -m unittest -v test_vehicle_speed

No GPU, model weights or ultralytics are needed: the end-to-end test injects a scripted
detector that reports vehicles moving at known ground-truth speeds.
"""
import csv
import json
import logging
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

import vehicle_speed as vs

FPS = 30.0
EXAMPLE_JSON = Path(__file__).with_name("calibration.example.json")


def setUpModule():
    logging.disable(logging.CRITICAL)


def tearDownModule():
    logging.disable(logging.NOTSET)


def feed_constant(est, kph, frames, tid=1, zone="right", y0=10.0, start=1, class_id=2):
    """Feed a vehicle moving at a constant speed along the road axis; return the last output."""
    v = kph / 3.6
    out = None
    for k in range(frames):
        frame_idx = start + k
        ground = vs.GroundPoint(zone, 5.0, y0 + v * (k + 1) / FPS)
        out = est.update(tid, class_id, frame_idx, ground)
    return out


# --------------------------------------------------------------------------------- geometry
class GeometryTests(unittest.TestCase):
    def test_homography_maps_polygon_corners_to_the_road_rectangle(self):
        cal = vs.DEFAULT_CALIBRATION
        for spec in cal.zones:
            zone = vs.Zone(spec, cal.reference_size, cal)
            width_m = spec.lanes * cal.lane_width_m
            expected = [(0, 0), (width_m, 0), (width_m, cal.visible_length_m),
                        (0, cal.visible_length_m)]
            for (px, py), (ex, ey) in zip(spec.corners, expected):
                x_m, y_m = zone.to_road(px, py)
                self.assertAlmostEqual(x_m, ex, delta=1e-3)
                self.assertAlmostEqual(y_m, ey, delta=1e-3)

    def test_calibration_is_resolution_independent(self):
        cfg = vs.Config()
        for size in [(960, 540), (1280, 720), (1920, 1080), (3840, 2160)]:
            zones = vs.ZoneSet.from_calibration(vs.DEFAULT_CALIBRATION, size, cfg.zone_margin_frac)
            zone = next(z for z in zones.zones if z.name == "right")
            inv = np.linalg.inv(zone.homography)
            est = vs.SpeedEstimator(cfg, FPS)
            out = None
            for i in range(1, 60):
                p = inv @ np.array([5.0, 8.0 + (50 / 3.6) * i / FPS, 1.0])
                out = est.update(1, 2, i, zones.locate(p[0] / p[2], p[1] / p[2]))
            self.assertAlmostEqual(out, 50.0, delta=0.01, msg=str(size))

    def test_zone_is_chosen_by_polygon_not_by_a_fixed_x_threshold(self):
        # The old code used `cx < width/2 + 80` (= 1040 px) and so measured this point, which
        # lies inside the right-hand polygon, with the LEFT homography.
        zones = vs.ZoneSet.from_calibration(vs.DEFAULT_CALIBRATION, (1920, 1080), 0.03)
        self.assertEqual(zones.locate(950, 800).zone, "right")
        self.assertEqual(zones.locate(300, 800).zone, "left")

    def test_points_outside_the_calibrated_area_are_rejected(self):
        zones = vs.ZoneSet.from_calibration(vs.DEFAULT_CALIBRATION, (1920, 1080), 0.03)
        self.assertIsNone(zones.locate(1800, 700))
        self.assertIsNone(zones.locate(10, 700))
        self.assertIsNone(zones.locate(960, 50))

    def test_small_overshoot_is_tolerated(self):
        zones = vs.ZoneSet.from_calibration(vs.DEFAULT_CALIBRATION, (1920, 1080), 0.03)
        self.assertEqual(zones.locate(60, 700).zone, "left")      # ~28 px outside the edge

    def test_truncated_boxes_are_detected(self):
        w, h, m = 1920, 1080, 3.0
        self.assertTrue(vs.touches_border((100, 100, 200, 1079), w, h, m))   # cut at the bottom
        self.assertTrue(vs.touches_border((0, 100, 200, 300), w, h, m))      # cut on the left
        self.assertTrue(vs.touches_border((1700, 100, 1920, 300), w, h, m))  # cut on the right
        self.assertFalse(vs.touches_border((100, 0, 200, 300), w, h, m))     # top is irrelevant
        self.assertFalse(vs.touches_border((100, 100, 200, 300), w, h, m))


# --------------------------------------------------------------------------------- estimator
class EstimatorTests(unittest.TestCase):
    def setUp(self):
        self.cfg = vs.Config()
        self.est = vs.SpeedEstimator(self.cfg, FPS)

    def test_constant_speeds_are_recovered_exactly(self):
        for kph in (5, 30, 50, 90, 130):
            est = vs.SpeedEstimator(self.cfg, FPS)
            self.assertAlmostEqual(feed_constant(est, kph, 60), kph, delta=kph * 1e-6)

    def test_display_gate_and_statistics_gate(self):
        v = 50 / 3.6
        shown, rows_after = [], []
        for i in range(1, 16):
            out = self.est.update(1, 2, i, vs.GroundPoint("right", 5.0, 10 + v * i / FPS))
            shown.append(out)
            rows_after.append(len(self.est.summary_rows()))
        self.assertTrue(all(s is None for s in shown[:7]))        # samples 1..7: warm-up
        self.assertIsNotNone(shown[7])                            # 8th sample: shown
        self.assertEqual(rows_after[11], 0)                       # 12 samples: not yet logged
        self.assertEqual(rows_after[12], 1)                       # 13 samples: logged

    def test_stationary_vehicle_shows_zero_instead_of_vanishing(self):
        out = None
        for i in range(1, 40):
            out = self.est.update(1, 2, i, vs.GroundPoint("right", 5.0, 20.0))
        self.assertEqual(out, 0.0)
        (_, _, _, avg, mx), = self.est.summary_rows()
        self.assertEqual((avg, mx), (0.0, 0.0))

    def test_stop_and_go_average_counts_the_stopped_time(self):
        # 2 s at 30 km/h, 2 s stopped, 2 s at 30 km/h: the true time-average is 20 km/h.
        # The old code discarded the stopped samples and logged ~29 km/h.
        y, v, frame_idx = 5.0, 30 / 3.6, 0
        for seconds, speed in ((2, v), (2, 0.0), (2, v)):
            for _ in range(int(seconds * FPS)):
                frame_idx += 1
                y += speed / FPS
                self.est.update(1, 2, frame_idx, vs.GroundPoint("right", 5.0, y))
        (_, _, _, avg, _), = self.est.summary_rows()
        self.assertTrue(17.0 < avg < 23.0, avg)

    def test_implausible_sample_is_ignored_and_does_not_poison_later_estimates(self):
        v = 50 / 3.6
        feed_constant(self.est, 50, 40)
        jump = vs.GroundPoint("right", 5.0, 10 + v * 41 / FPS + 500.0)       # e.g. an ID swap
        self.assertAlmostEqual(self.est.update(1, 2, 41, jump), 50.0, delta=1e-6)   # held
        back = vs.GroundPoint("right", 5.0, 10 + v * 42 / FPS)
        self.assertAlmostEqual(self.est.update(1, 2, 42, back), 50.0, delta=1e-6)   # recovered
        (_, _, _, avg, mx), = self.est.summary_rows()
        self.assertAlmostEqual(avg, 50.0, delta=1e-6)
        self.assertAlmostEqual(mx, 50.0, delta=1e-6)

    def test_changing_zone_restarts_the_history(self):
        v = 50 / 3.6
        feed_constant(self.est, 50, 30, zone="right")
        seen = []
        for k in range(1, 31):                                  # same motion, other coordinate frame
            g = vs.GroundPoint("left", 100.0, 200.0 + v * k / FPS)
            seen.append(self.est.update(1, 2, 30 + k, g))
        self.assertTrue(all(s is not None and s < 55 for s in seen))          # no spike, no gap
        self.assertAlmostEqual(seen[-1], 50.0, delta=1e-6)

    def test_long_gap_restarts_the_history(self):
        feed_constant(self.est, 50, 20)
        far = vs.GroundPoint("right", 5.0, 60.0)
        for k in range(12):                                     # re-appears 3 s later, elsewhere
            out = self.est.update(1, 2, 20 + 90 + k, far)
        self.assertEqual(out, 0.0)                              # parked there: 0, not a huge speed

    def test_last_speed_is_held_briefly_when_no_position_is_available(self):
        feed_constant(self.est, 50, 30)
        hold = round(self.cfg.speed_hold_s * FPS)
        self.assertAlmostEqual(self.est.update(1, 2, 30 + hold, None), 50.0, delta=1e-6)
        self.assertIsNone(self.est.update(1, 2, 30 + hold + 1, None))

    def test_class_label_is_a_majority_vote(self):
        for i, cls_id in enumerate([2, 2, 5, 2, 7, 2], start=1):
            self.est.update(1, cls_id, i, None)
        self.assertEqual(self.est.class_name(1), "Car")
        self.assertEqual(self.est.class_name(99), "Vehicle")

    def test_tracks_are_independent(self):
        feed_constant(self.est, 40, 30, tid=1)
        out = feed_constant(self.est, 80, 30, tid=2)
        self.assertAlmostEqual(self.est.speed(1, 30), 40.0, delta=1e-6)
        self.assertAlmostEqual(out, 80.0, delta=1e-6)

    def test_prune_frees_buffers_but_keeps_statistics(self):
        feed_constant(self.est, 50, 30)
        self.est.prune(10_000)
        self.assertEqual(len(self.est.summary_rows()), 1)
        self.assertEqual(len(self.est._tracks[1].samples), 0)

    def test_config_is_validated(self):
        for bad in (dict(window_frames=1), dict(min_track_frames=1), dict(min_stats_samples=2),
                    dict(min_stats_samples=99), dict(stationary_kph=500.0),
                    dict(green_below_kph=120.0), dict(max_gap_s=0)):
            with self.assertRaises(ValueError, msg=str(bad)):
                replace(vs.Config(), **bad)


# --------------------------------------------------------------------------------- rendering
class RenderingTests(unittest.TestCase):
    def test_speed_colour_boundaries(self):
        self.assertEqual(vs.speed_color(59.99, 60, 100), vs.GREEN)
        self.assertEqual(vs.speed_color(60.0, 60, 100), vs.AMBER)
        self.assertEqual(vs.speed_color(99.99, 60, 100), vs.AMBER)
        self.assertEqual(vs.speed_color(100.0, 60, 100), vs.RED)

    def test_legend_text_follows_the_thresholds(self):
        texts = [t for t, _ in vs.legend_entries(50, 90)]
        self.assertEqual(texts, ["< 50 km/h", "50-90 km/h", "90+ km/h"])

    def test_labels_stay_inside_the_frame_and_do_not_overlap(self):
        w, h = 640, 360
        r = vs.Renderer(vs.Config(), w, h)
        frame = np.zeros((h, w, 3), np.uint8)
        r.begin_frame()
        for _ in range(4):                                      # four vehicles stacked on one spot
            r.draw_label(frame, (300, 200, 360, 260), "Car (88 km/h)", vs.AMBER)
        for box in ((0, 0, 40, 40), (w - 40, h - 40, w, h), (w - 30, 0, w, 30)):
            r.draw_label(frame, box, "Truck (120 km/h)", vs.RED)
        for x1, y1, x2, y2 in r.placed_rects:
            self.assertTrue(0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h, (x1, y1, x2, y2))
        stacked = r.placed_rects[:4]
        for i in range(4):
            for j in range(i + 1, 4):
                self.assertFalse(vs._overlaps(stacked[i], stacked[j]))

    def test_labels_are_never_crossed_by_a_box_line(self):
        # The farther vehicle's box edge (y = 146) runs straight through the nearer vehicle's
        # label. Boxes are drawn first, so the label background must win.
        w, h = 640, 360
        r = vs.Renderer(vs.Config(), w, h)
        frame = np.zeros((h, w, 3), np.uint8)
        r.begin_frame()
        near, far = (200, 150, 300, 250), (190, 100, 400, 146)
        r.draw_box(frame, far, vs.RED, None)
        r.draw_box(frame, near, vs.GREEN, 40.0)
        r.draw_label(frame, near, "Car (40 km/h)", vs.GREEN)
        x1, y1, x2, y2 = r.placed_rects[0]
        self.assertTrue(y1 < 146 < y2)                                   # the edge crosses the label
        self.assertEqual(tuple(int(c) for c in frame[146, x2 + 5]), vs.RED)      # visible beside it
        self.assertEqual(tuple(int(c) for c in frame[146, x1 + 1]), (20, 20, 20))  # never over it

    def test_legend_is_drawn_with_the_right_colours(self):
        r = vs.Renderer(vs.Config(), 1920, 1080)
        frame = np.zeros((1080, 1920, 3), np.uint8)
        r.draw_legend(frame)
        for _, color, (x1, y1, x2, y2), _ in r.legend_layout():
            self.assertEqual(tuple(int(c) for c in frame[(y1 + y2) // 2, (x1 + x2) // 2]), color)


# --------------------------------------------------------------------------------- calibration
class CalibrationTests(unittest.TestCase):
    @staticmethod
    def write(tmp, data, name="cal.json"):
        path = os.path.join(tmp, name)
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(data if isinstance(data, str) else json.dumps(data))
        return path

    def test_shipped_example_file_matches_the_builtin_default(self):
        self.assertEqual(vs.load_calibration(str(EXAMPLE_JSON)), vs.DEFAULT_CALIBRATION)

    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = self.write(tmp, vs.calibration_to_dict(vs.DEFAULT_CALIBRATION))
            self.assertEqual(vs.load_calibration(path), vs.DEFAULT_CALIBRATION)

    def test_invalid_calibrations_are_rejected_with_a_clear_error(self):
        good = vs.calibration_to_dict(vs.DEFAULT_CALIBRATION)

        def mutated(change):
            data = json.loads(json.dumps(good))
            change(data)
            return data

        def swap_corners(d):                       # far-right <-> near-right: a self-crossing bow-tie
            c = d["zones"][0]["corners"]
            c[1], c[2] = c[2], c[1]

        cases = {
            "missing key": mutated(lambda d: d.pop("lane_width_m")),
            "no zones": mutated(lambda d: d.update(zones=[])),
            "three corners": mutated(lambda d: d["zones"][0]["corners"].pop()),
            "bow-tie corner order": mutated(swap_corners),
            "collinear corners": mutated(lambda d: d["zones"][0].update(
                corners=[[0, 0], [10, 10], [20, 20], [30, 30]])),
            "zero lanes": mutated(lambda d: d["zones"][0].update(lanes=0)),
            "fractional lanes": mutated(lambda d: d["zones"][0].update(lanes=2.5)),
            "negative length": mutated(lambda d: d.update(visible_length_m=-5)),
            "duplicate names": mutated(lambda d: d["zones"][1].update(name="left")),
            "bad reference size": mutated(lambda d: d.update(reference_size=[1920])),
            "not an object": [1, 2, 3],
        }
        with tempfile.TemporaryDirectory() as tmp:
            for label, data in cases.items():
                with self.subTest(label), self.assertRaises(vs.CalibrationError):
                    vs.load_calibration(self.write(tmp, data))
            with self.assertRaises(vs.CalibrationError):                  # not JSON at all
                vs.load_calibration(self.write(tmp, "{ nope"))
            with self.assertRaises(FileNotFoundError):
                vs.load_calibration(os.path.join(tmp, "missing.json"))

    def test_cli_flag_and_error_exit_code(self):
        self.assertEqual(vs.parse_args(["--calibration", "x.json"]).calibration_path, "x.json")
        self.assertEqual(vs.main(["--calibration", "definitely_missing.json"]), 1)


# --------------------------------------------------------------------------------- pipeline
class Scene:
    """Ground-truth road scene projected into the image through the zone homographies."""

    def __init__(self, size, cfg, calibration=vs.DEFAULT_CALIBRATION):
        self.zones = vs.ZoneSet.from_calibration(calibration, size, cfg.zone_margin_frac)
        self.inv = {z.name: np.linalg.inv(z.homography) for z in self.zones.zones}
        self.ui = size[1] / 1080.0

    def box(self, zone, x_m, y_m, jitter=None):
        p = self.inv[zone] @ np.array([x_m, y_m, 1.0])
        cx, by = p[0] / p[2], p[1] / p[2]
        if jitter is not None:
            cx, by = cx + jitter.normal(0, 0.5), by + jitter.normal(0, 0.5)
        w, h = 70 * self.ui, 50 * self.ui
        return (cx - w / 2, by - h, cx + w / 2, by)


class PipelineTests(unittest.TestCase):
    SIZE = (960, 540)
    FRAMES = 100
    LAST_VEHICLE_FRAME = 85            # frames 86..100 contain no detections at all

    def make_video(self, path):
        writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, self.SIZE)
        self.assertTrue(writer.isOpened())
        base = np.tile(np.linspace(60, 120, self.SIZE[0], dtype=np.uint8), (self.SIZE[1], 1))
        frame = cv2.merge([base, base, base])
        for _ in range(self.FRAMES):
            writer.write(frame)
        writer.release()

    def test_end_to_end_with_scripted_detector(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "in.mp4")
            self.make_video(src)
            cfg = replace(vs.Config(), video_in=src, video_out=os.path.join(tmp, "out.mp4"),
                          log_csv=os.path.join(tmp, "log.csv"))
            scene, rng, state = Scene(self.SIZE, cfg), np.random.default_rng(5), {"n": 0}

            def detector(_frame):
                state["n"] += 1
                n = state["n"]
                if n > self.LAST_VEHICLE_FRAME:
                    return []
                moving = scene.box("right", 5.0, 8.0 + (50 / 3.6) * n / FPS)        # 50 km/h
                parked = scene.box("left", 8.0, 30.0, jitter=rng)                    # 0 km/h
                return [vs.Detection(1, 2, 0.9, moving), vs.Detection(2, 7, 0.8, parked)]

            self.assertEqual(vs.run(cfg, detector=detector), 0)

            with open(cfg.log_csv, newline="", encoding="utf-8") as fh:
                rows = {int(r["track_id"]): r for r in csv.DictReader(fh)}
            self.assertEqual(rows[1]["class"], "Car")
            self.assertAlmostEqual(float(rows[1]["avg_kph"]), 50.0, delta=1.0)
            self.assertAlmostEqual(float(rows[1]["max_kph"]), 50.0, delta=2.0)
            if 2 in rows:                                       # the parked truck must read ~0
                self.assertEqual(rows[2]["class"], "Truck")
                self.assertLess(float(rows[2]["max_kph"]), 6.0)

            cap = cv2.VideoCapture(cfg.video_out)
            frames = []
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                frames.append(f)
            cap.release()
            self.assertEqual(len(frames), self.FRAMES)
            self.assertEqual(frames[0].shape[:2], (self.SIZE[1], self.SIZE[0]))

            # The legend must be present even on frames without any detection (it used to vanish).
            renderer = vs.Renderer(cfg, *self.SIZE)
            _, _, (x1, y1, x2, y2), _ = renderer.legend_layout()[0]
            b, g, r = (int(c) for c in frames[94][(y1 + y2) // 2, (x1 + x2) // 2])
            self.assertTrue(g > 150 and b < 90 and r < 90, (b, g, r))

    def test_custom_calibration_file_drives_the_pipeline(self):
        # One zone only, at a different place and scale than the built-in example. A vehicle inside
        # it must read 36 km/h; a moving vehicle outside every zone must not get any speed.
        cal = vs.Calibration(reference_size=self.SIZE, lane_width_m=3.5, visible_length_m=40.0,
                             zones=(vs.ZoneSpec("only", lanes=2, corners=(
                                 (300, 200), (500, 200), (700, 520), (100, 520))),),
                             description="test camera")
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "in.mp4")
            self.make_video(src)
            cal_path = os.path.join(tmp, "cal.json")
            with open(cal_path, "w", encoding="utf-8") as fh:
                json.dump(vs.calibration_to_dict(cal), fh)
            cfg = replace(vs.Config(), video_in=src, video_out=os.path.join(tmp, "o.mp4"),
                          log_csv=os.path.join(tmp, "l.csv"), calibration_path=cal_path)
            scene, state = Scene(self.SIZE, cfg, cal), {"n": 0}

            def detector(_frame):
                state["n"] += 1
                n = state["n"]
                inside = scene.box("only", 3.5, 5.0 + 10.0 * n / FPS)               # 36 km/h
                x = 820 + n                                                          # outside the zone
                outside = (x, 250.0, x + 40.0, 300.0)
                return [vs.Detection(1, 2, 0.9, inside), vs.Detection(2, 2, 0.9, outside)]

            self.assertEqual(vs.run(cfg, detector=detector), 0)
            with open(cfg.log_csv, newline="", encoding="utf-8") as fh:
                rows = {int(r["track_id"]): r for r in csv.DictReader(fh)}
            self.assertAlmostEqual(float(rows[1]["avg_kph"]), 36.0, delta=1.0)
            self.assertNotIn(2, rows)

    def test_max_frames_limits_the_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "in.mp4")
            self.make_video(src)
            cfg = replace(vs.Config(), video_in=src, video_out=os.path.join(tmp, "o.mp4"),
                          log_csv=os.path.join(tmp, "l.csv"), max_frames=20)
            self.assertEqual(vs.run(cfg, detector=lambda frame: []), 0)
            cap = cv2.VideoCapture(cfg.video_out)
            count = 0
            while cap.read()[0]:
                count += 1
            cap.release()
            self.assertEqual(count, 20)
            with open(cfg.log_csv, encoding="utf-8") as fh:        # header only, but present
                self.assertEqual(len(fh.readlines()), 1)

    def test_show_zones_overlay_tints_the_calibrated_area(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "in.mp4")
            self.make_video(src)
            base_cfg = replace(vs.Config(), video_in=src, log_csv=os.path.join(tmp, "l.csv"),
                               max_frames=3)
            pixels = {}
            for flag in (False, True):
                cfg = replace(base_cfg, show_zones=flag,
                              video_out=os.path.join(tmp, f"o_{flag}.mp4"))
                self.assertEqual(vs.run(cfg, detector=lambda frame: []), 0)
                cap = cv2.VideoCapture(cfg.video_out)
                ok, frame = cap.read()
                cap.release()
                self.assertTrue(ok)
                pixels[flag] = frame[400, 520].astype(int)       # inside the right-hand zone
            self.assertGreater(int(np.abs(pixels[True] - pixels[False]).max()), 12)

    def test_missing_input_gives_a_clear_error(self):
        cfg = replace(vs.Config(), video_in="definitely_missing.mp4")
        with self.assertRaises(FileNotFoundError):
            vs.run(cfg, detector=lambda frame: [])
        self.assertEqual(vs.main(["--source", "definitely_missing.mp4"]), 1)

    def test_unwritable_codec_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = os.path.join(tmp, "in.mp4")
            self.make_video(src)
            cfg = replace(vs.Config(), video_in=src, video_out=os.path.join(tmp, "o.mp4"),
                          log_csv=os.path.join(tmp, "l.csv"), codec="zzzz")
            with self.assertRaises(RuntimeError):
                vs.run(cfg, detector=lambda frame: [])


# --------------------------------------------------------------------------------- CLI
class CliTests(unittest.TestCase):
    def test_defaults_match_config(self):
        self.assertEqual(vs.parse_args([]), vs.Config())

    def test_overrides(self):
        cfg = vs.parse_args(["--source", "a.mp4", "--max-frames", "5", "--show-zones",
                             "--device", "cpu", "--conf", "0.3"])
        self.assertEqual((cfg.video_in, cfg.max_frames, cfg.show_zones, cfg.device, cfg.conf),
                         ("a.mp4", 5, True, "cpu", 0.3))


if __name__ == "__main__":
    unittest.main(verbosity=2)
