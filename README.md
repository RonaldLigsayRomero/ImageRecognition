# Image & Video Recognition

Python scripts for webcam capture, single-image classification (Vision Transformer), QR code decoding, optional OCR, and multi-object video recognition (YOLOS) on Windows.

## Scripts

- **`test_cam.py`** — Captures a test frame from the default Windows webcam (trying DirectShow, Media Foundation, and default OpenCV backends) and falls back to a native File Explorer picker if no camera is available.
- **`recognize_image.py`** — Recognizes a single image using `google/vit-base-patch16-224` (Top-K ImageNet classification), decodes QR codes with OpenCV, runs optional OCR with `pytesseract` (when Tesseract is installed), and saves an annotated copy (`recognized_output.jpg`).
- **`recognize_video.py`** — Runs multi-object detection across a video file or webcam stream using `hustvl/yolos-tiny` (80 COCO classes), saves an annotated `.mp4` with bounding boxes and confidence labels, prints a per-object summary table, and optionally exports a JSON timeline.

## Setup

```powershell
python -m pip install -r requirements.txt
```

Pretrained Hugging Face models are downloaded automatically on first run and cached locally.

## Usage

```powershell
# Test webcam capture (falls back to File Explorer)
python test_cam.py

# Recognize an image (opens File Explorer if no path is given)
python recognize_image.py
python recognize_image.py path\to\image.jpg
python recognize_image.py --webcam

# Recognize objects in a video (opens File Explorer if no path is given)
python recognize_video.py
python recognize_video.py path\to\video.mp4 --show --json report.json
python recognize_video.py path\to\video.mp4 --every 1 --threshold 0.7
```
