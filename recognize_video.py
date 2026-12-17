"""Video object recognition program using YOLOS (Transformers + PyTorch) and OpenCV.

Features:
- Accepts a video file path via CLI, opens Windows File Explorer if omitted,
  or captures live from webcam (--webcam).
- Detects multiple objects per frame (80 COCO classes: person, monitor/tv,
  keyboard, mouse, cup, bottle, handbag, etc.) using hustvl/yolos-tiny.
- Draws color-coded bounding boxes and confidence labels onto an annotated
  output video (<name>_recognized.mp4).
- Prints a summary of every object detected across the video with peak
  confidence, frame counts, and first/last timestamps.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import time
import tkinter as tk
from tkinter import filedialog

import cv2
import numpy as np
from PIL import Image

DEFAULT_MODEL = "hustvl/yolos-tiny"


@dataclass
class Detection:
    label: str
    score: float
    box: tuple[int, int, int, int]  # (x1, y1, x2, y2)


def select_video_via_explorer(initial_dir: Path | None = None) -> Path | None:
    """Open a native File Explorer dialog to pick a video file."""
    root = tk.Tk()
    try:
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askopenfilename(
            title="Select a video for object recognition",
            initialdir=str(initial_dir or Path.cwd()),
            filetypes=[
                ("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv *.webm"),
                ("All files", "*.*"),
            ],
        )
        return Path(selected) if selected else None
    finally:
        root.destroy()


def open_webcam_capture() -> cv2.VideoCapture:
    """Try opening the default Windows webcam across common backends."""
    for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
        cap = cv2.VideoCapture(0, backend)
        if cap.isOpened():
            return cap
        cap.release()
    raise RuntimeError("Could not open default camera (index 0).")


def color_for_label(label: str) -> tuple[int, int, int]:
    """Deterministic bright BGR color for a given class label."""
    h = abs(hash(label))
    return (
        80 + (h % 175),
        80 + ((h // 7) % 175),
        80 + ((h // 49) % 175),
    )


def draw_detections(
    frame_bgr: np.ndarray,
    detections: list[Detection],
    timestamp_sec: float,
) -> np.ndarray:
    """Overlay bounding boxes, labels, and HUD summary on a BGR frame."""
    out = frame_bgr.copy()
    height, width = out.shape[:2]
    scale = max(0.55, min(width, height) / 1000.0)
    thickness = max(2, int(round(scale * 2.5)))

    for det in detections:
        x1, y1, x2, y2 = det.box
        color = color_for_label(det.label)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)

        text = f"{det.label} {det.score * 100:.0f}%"
        (tw, th), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, scale, max(1, thickness - 1)
        )
        text_y = max(th + 8, y1)
        cv2.rectangle(
            out,
            (x1, text_y - th - baseline - 6),
            (x1 + tw + 8, text_y),
            color,
            cv2.FILLED,
        )
        cv2.putText(
            out,
            text,
            (x1 + 4, text_y - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            (0, 0, 0),
            max(1, thickness - 1),
            cv2.LINE_AA,
        )

    hud = f"t={timestamp_sec:05.2f}s | objects={len(detections)}"
    (hw, hh), hbase = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    cv2.rectangle(out, (10, 10), (22 + hw, 24 + hh + hbase), (20, 20, 20), cv2.FILLED)
    cv2.putText(
        out,
        hud,
        (16, 18 + hh),
        cv2.FONT_HERSHEY_SIMPLEX,
        scale,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return out


class ObjectDetector:
    """Lazy-loaded YOLOS multi-object detector (runs without torchvision/timm)."""

    def __init__(self, model_id: str = DEFAULT_MODEL, threshold: float = 0.5) -> None:
        import torch
        from transformers import YolosForObjectDetection, YolosImageProcessorPil

        self.torch = torch
        self.threshold = threshold
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Loading object detection model '{model_id}' on {self.device}...")
        self.processor = YolosImageProcessorPil.from_pretrained(model_id)
        self.model = YolosForObjectDetection.from_pretrained(model_id).to(self.device)
        self.model.eval()

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        inputs = self.processor(images=pil_img, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        with self.torch.no_grad():
            outputs = self.model(**inputs)

        target_sizes = self.torch.tensor([pil_img.size[::-1]], device=self.device)
        result = self.processor.post_process_object_detection(
            outputs, threshold=self.threshold, target_sizes=target_sizes
        )[0]

        h, w = frame_bgr.shape[:2]
        detections: list[Detection] = []
        for score, label_id, box in zip(
            result["scores"].tolist(),
            result["labels"].tolist(),
            result["boxes"].tolist(),
        ):
            x1, y1, x2, y2 = box
            detections.append(
                Detection(
                    label=self.model.config.id2label[int(label_id)],
                    score=float(score),
                    box=(
                        max(0, min(w - 1, int(round(x1)))),
                        max(0, min(h - 1, int(round(y1)))),
                        max(0, min(w - 1, int(round(x2)))),
                        max(0, min(h - 1, int(round(y2)))),
                    ),
                )
            )
        detections.sort(key=lambda d: d.score, reverse=True)
        return detections


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run multi-object recognition on a video file or webcam stream."
    )
    parser.add_argument(
        "video",
        nargs="?",
        type=Path,
        help="Path to a video file. If omitted, opens File Explorer.",
    )
    parser.add_argument(
        "--webcam",
        action="store_true",
        help="Run live recognition from the default webcam (press 'q' to quit).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Hugging Face YOLOS model ID (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Minimum detection confidence threshold in [0, 1] (default: 0.5).",
    )
    parser.add_argument(
        "--every",
        type=int,
        default=5,
        help="Run neural inference every N frames and reuse boxes in between (default: 5).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path for annotated output video (default: <input_stem>_recognized.mp4).",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not save an annotated output video.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Display a live OpenCV preview window while processing (press 'q' to stop).",
    )
    parser.add_argument(
        "--json",
        dest="json_path",
        type=Path,
        default=None,
        help="Optional path to save detection summary and timeline as JSON.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stride = max(1, args.every)

    video_path: Path | None = None
    if args.webcam:
        cap = open_webcam_capture()
        source_name = "webcam"
        out_path = args.output or Path("webcam_recognized.mp4")
    else:
        if args.video is not None:
            video_path = args.video
        else:
            video_path = select_video_via_explorer(Path.cwd())
            if video_path is None:
                print("No video selected. Exiting.")
                return

        if not video_path.exists():
            raise FileNotFoundError(f"Video not found: {video_path}")

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video file: {video_path}")
        source_name = str(video_path.resolve())
        out_path = args.output or video_path.with_name(f"{video_path.stem}_recognized.mp4")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        fps = 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    print(f"\nVideo source : {source_name}")
    if total_frames > 0:
        print(
            f"Metadata     : {width}x{height} @ {fps:.2f} fps "
            f"({total_frames} frames, {total_frames / fps:.2f}s)"
        )
    else:
        print(f"Metadata     : {width}x{height} @ {fps:.2f} fps (live stream)")

    detector = ObjectDetector(model_id=args.model, threshold=args.threshold)

    writer: cv2.VideoWriter | None = None
    if not args.no_save and width > 0 and height > 0:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            print(f"Warning: could not open VideoWriter for {out_path}; skipping save.")
            writer = None

    stats: dict[str, dict[str, float | int]] = defaultdict(
        lambda: {
            "inferred_frames": 0,
            "max_confidence": 0.0,
            "first_seen_sec": float("inf"),
            "last_seen_sec": 0.0,
        }
    )
    timeline: list[dict[str, object]] = []
    latest_detections: list[Detection] = []
    frame_idx = 0
    inferred_count = 0
    t0 = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok or frame is None:
                break

            timestamp_sec = frame_idx / fps

            if frame_idx % stride == 0:
                latest_detections = detector.detect(frame)
                inferred_count += 1

                seen_in_frame: dict[str, float] = {}
                for det in latest_detections:
                    seen_in_frame[det.label] = max(
                        seen_in_frame.get(det.label, 0.0), det.score
                    )

                for label, best_score in seen_in_frame.items():
                    s = stats[label]
                    s["inferred_frames"] = int(s["inferred_frames"]) + 1
                    s["max_confidence"] = max(float(s["max_confidence"]), best_score)
                    s["first_seen_sec"] = min(float(s["first_seen_sec"]), timestamp_sec)
                    s["last_seen_sec"] = max(float(s["last_seen_sec"]), timestamp_sec)

                timeline.append(
                    {
                        "frame": frame_idx,
                        "time_sec": round(timestamp_sec, 2),
                        "objects": [
                            {
                                "label": d.label,
                                "confidence": round(d.score, 4),
                                "box": list(d.box),
                            }
                            for d in latest_detections
                        ],
                    }
                )

                if total_frames > 0 and (inferred_count == 1 or inferred_count % 10 == 0):
                    pct = (frame_idx + 1) / total_frames * 100
                    labels_str = ", ".join(sorted(seen_in_frame)) or "none"
                    print(
                        f"  [{pct:5.1f}%] frame {frame_idx + 1}/{total_frames} "
                        f"({timestamp_sec:.2f}s): {labels_str}"
                    )

            annotated = draw_detections(frame, latest_detections, timestamp_sec)
            if writer is not None:
                writer.write(annotated)

            if args.show or args.webcam:
                cv2.imshow("Video Recognition (press 'q' to quit)", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show or args.webcam:
            cv2.destroyAllWindows()

    elapsed = time.perf_counter() - t0
    print(
        f"\nProcessed {frame_idx} frames ({inferred_count} inferences, stride={stride}) "
        f"in {elapsed:.1f}s."
    )

    if stats:
        print("\nDetected Objects Summary:")
        print(f"  {'Object':<20} {'Max Conf':>9} {'Seen In':>12} {'Time Range':>16}")
        print(f"  {'-' * 20} {'-' * 9} {'-' * 12} {'-' * 16}")
        ordered = sorted(
            stats.items(),
            key=lambda kv: (int(kv[1]["inferred_frames"]), float(kv[1]["max_confidence"])),
            reverse=True,
        )
        for label, s in ordered:
            seen_str = f"{int(s['inferred_frames'])}/{inferred_count}"
            trange = f"{float(s['first_seen_sec']):.1f}s - {float(s['last_seen_sec']):.1f}s"
            print(
                f"  {label:<20} {float(s['max_confidence']) * 100:8.1f}% "
                f"{seen_str:>12} {trange:>16}"
            )
    else:
        print(f"\nNo objects detected above threshold={args.threshold}.")

    if writer is not None:
        print(f"\nSaved annotated video to: {out_path.resolve()}")

    if args.json_path is not None:
        payload = {
            "source": source_name,
            "model": args.model,
            "threshold": args.threshold,
            "fps": round(fps, 3),
            "frames_processed": frame_idx,
            "inferences": inferred_count,
            "summary": {
                label: {
                    "inferred_frames": int(s["inferred_frames"]),
                    "max_confidence": round(float(s["max_confidence"]), 4),
                    "first_seen_sec": round(float(s["first_seen_sec"]), 2),
                    "last_seen_sec": round(float(s["last_seen_sec"]), 2),
                }
                for label, s in stats.items()
            },
            "timeline": timeline,
        }
        args.json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Saved JSON report to   : {args.json_path.resolve()}")


if __name__ == "__main__":
    main()
