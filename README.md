# Vehicle Speed Estimation

Detect and track vehicles in a **fixed-camera** video, convert their position from image pixels to
metres on the road plane, and estimate each vehicle's speed. Produces an annotated video and a
per-vehicle CSV log.

> **Read [Calibrating your camera](#calibrating-your-camera) before trusting any number.**
> The speeds are only as accurate as the calibration of *your* camera. The bundled example file
> was measured for one specific camera and gives wrong speeds on any other video.

## How it works

1. **Detect and track**: Ultralytics YOLO with ByteTrack gives every vehicle a stable ID.
2. **Ground point**: the bottom-centre of the bounding box approximates where the tyres touch the road.
3. **Homography**: each road *zone* (a quadrilateral you mark once) maps image pixels to metres on the road plane.
4. **Speed**: a least-squares line through the last ~25 positions gives the velocity. Implausible jumps
   are rejected, and stopped vehicles read 0 km/h.
5. **Output**: colour-coded boxes (green < 60, amber 60-100, red 100+ km/h), a legend,
   `output_speed.mp4` and `speed_log.csv`.

## Install

Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

A GPU is optional but strongly recommended (`--device 0`). For NVIDIA GPUs, install the PyTorch build
that matches your CUDA version first (see pytorch.org). The YOLO weights are downloaded automatically
on first use.

## Quick start

```bash
# 1. check that the zones line up with the road (first 300 frames only)
python vehicle_speed.py --source video.mp4 --calibration my_camera.json --show-zones --max-frames 300

# 2. process the whole video
python vehicle_speed.py --source video.mp4 --calibration my_camera.json --device 0
```

Outputs `output_speed.mp4` and `speed_log.csv` (change with `--output` and `--csv`).
`python vehicle_speed.py --help` lists every option; all tunables live in the `Config` dataclass at
the top of `vehicle_speed.py`.

If you omit `--calibration`, a built-in example is used and a warning is printed.

## Calibrating your camera

Requirements: a **static** camera and a reasonably flat, straight stretch of road.

1. Copy `calibration.example.json` to `my_camera.json`.
2. For each carriageway pick four points on the road surface that form a rectangle *on the ground*
   (lane lines and kerbs make good edges). List them in this order, as seen in the image:
   **1 far-left, 2 far-right, 3 near-right, 4 near-left**. Read the pixel coordinates from any image
   viewer, using a frame of your video.
3. Fill in the numbers:

   | key | meaning |
   |---|---|
   | `reference_size` | `[width, height]` of the frame you measured on. Other resolutions are rescaled automatically. |
   | `lanes` | number of lanes inside the zone |
   | `lane_width_m` | width of one lane in metres |
   | `visible_length_m` | real distance along the road between the far edge (points 1-2) and the near edge (points 3-4) |

   `visible_length_m` is the **most sensitive number**: a 10 % error here makes every speed 10 % wrong.
   Measure it with a map's distance tool or from the spacing of the lane markings.
4. Run with `--show-zones` and check the overlay: the edges should follow the lane lines or kerbs and
   the corner numbers should appear in the order above.
5. If you can, validate against ground truth (for example a car driven at a known, steady speed).

```json
{
  "description": "My camera, 1920x1080",
  "reference_size": [1920, 1080],
  "lane_width_m": 3.5,
  "visible_length_m": 60.0,
  "zones": [
    { "name": "main", "lanes": 3, "corners": [[700, 400], [1200, 400], [1500, 1079], [300, 1079]] }
  ]
}
```

Notes:

- A vehicle whose ground point lies more than about 3 % of the frame width outside every zone gets no
  speed (grey box), because extrapolating a homography far outside its reference points is meaningless.
- Boxes touching the left, right or bottom frame edge are ignored for speed: they are cut off, so they
  no longer mark where the tyres touch the road.
- Invalid calibrations (wrong number of corners, self-crossing corner order, non-positive sizes, ...)
  are rejected at start-up with an explanatory message.

## Output

`speed_log.csv` columns: `track_id, class, frames_tracked, avg_kph, max_kph`.

Only vehicles with enough valid measurements are logged (`min_stats_samples`, default 13), and time
spent stopped counts as 0 km/h in the average.

## Tests

```bash
python -m unittest -v
```

No GPU, model weights or `ultralytics` are needed: the end-to-end test drives the whole pipeline with a
scripted detector that reports vehicles moving at known speeds.

## Limitations

- Fixed camera and flat road: the homography assumes every vehicle moves on a single plane.
- Accuracy drops with distance (one pixel covers more road) and under heavy occlusion or ID switches.
- These are estimates, not measurements. This is **not** a certified speed-measurement device and must
  not be used for enforcement or as legal evidence.
- Privacy: videos of public roads can show people and licence plates. Check local law before recording
  or publishing footage.

## License

GNU Affero General Public License v3.0 (see `LICENSE`). This project uses Ultralytics YOLO, which is
licensed under AGPL-3.0 (Ultralytics also offers a commercial Enterprise License); its pretrained
weights are AGPL-3.0 as well.

## Acknowledgements

[Ultralytics YOLO](https://github.com/ultralytics/ultralytics), [OpenCV](https://opencv.org/), and
ByteTrack (Zhang et al., ECCV 2022).
