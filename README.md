# CodeAlpha_ObjectDetection

Real-time object detection and tracking using **YOLOv8** (via `ultralytics`)
and **OpenCV**. Tracking uses YOLO's built-in ByteTrack integration, so each
detected object keeps a consistent ID across frames.

## Features
- Real-time video input from webcam or a video file
- Pre-trained YOLOv8 model for object detection (auto-downloads on first run)
- Frame-by-frame object tracking with persistent IDs
- Live display of bounding boxes, class labels, and track IDs

## Setup
```bash
pip install -r requirements.txt
python detect_and_track.py
```

### Options
```bash
python detect_and_track.py --source 0              # webcam (default)
python detect_and_track.py --source path/to/video.mp4
python detect_and_track.py --model yolov8s.pt       # use a larger/more accurate model
python detect_and_track.py --conf 0.5               # confidence threshold
```
Press `q` to quit the live window.

## Notes
- The first run downloads the YOLOv8 weights (`yolov8n.pt`, ~6MB) automatically.
- Requires a working webcam if not using `--source` with a video file.
- `yolov8n.pt` is the fastest/lightest model; use `yolov8s.pt` or `yolov8m.pt`
  for higher accuracy at the cost of speed.

## Tech Stack
Python, OpenCV, YOLOv8 (Ultralytics), ByteTrack

## Project Structure
```
CodeAlpha_ObjectDetection/
├── detect_and_track.py
├── requirements.txt
└── README.md
```
