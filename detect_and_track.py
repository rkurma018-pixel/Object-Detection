"""
CodeAlpha - Object Detection and Tracking
Real-time object detection + tracking using a pre-trained YOLOv8 model
(via the `ultralytics` package) with built-in ByteTrack tracking.

Usage:
    python detect_and_track.py                # use default webcam (index 0)
    python detect_and_track.py --source video.mp4   # use a video file
    python detect_and_track.py --source 1      # use a different camera index
"""

import argparse

import cv2
from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Real-time object detection and tracking")
    parser.add_argument(
        "--source",
        default="0",
        help="Video source: webcam index (e.g. 0) or path to a video file",
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="YOLOv8 model weights to use (downloaded automatically on first run)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.4,
        help="Minimum confidence threshold for detections",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # Allow numeric webcam indices to be passed as strings on the CLI
    source = int(args.source) if args.source.isdigit() else args.source

    model = YOLO(args.model)

    print("Starting object detection + tracking. Press 'q' to quit.")

    # model.track() runs detection + tracking (ByteTrack by default) frame by frame
    results = model.track(
        source=source,
        conf=args.conf,
        persist=True,   # keep track IDs consistent across frames
        stream=True,    # process frame-by-frame as a generator (memory efficient)
    )

    for result in results:
        frame = result.plot()  # draws boxes, class labels, and track IDs on the frame
        cv2.imshow("CodeAlpha - Object Detection & Tracking", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
