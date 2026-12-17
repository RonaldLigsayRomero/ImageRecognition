"""Image recognition program using ViT (Transformers + PyTorch) and OpenCV.

Features:
- Accepts an image path via CLI, captures from webcam (--webcam), or opens
  Windows File Explorer to pick a sample image.
- Classifies the image into Top-K ImageNet categories using a local Vision
  Transformer (google/vit-base-patch16-224, cached after first download).
- Automatically detects and decodes any QR codes via OpenCV.
- Automatically runs OCR if the Tesseract binary is installed.
- Saves an annotated image with the top label and any QR code boxes.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import tkinter as tk
from tkinter import filedialog

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

DEFAULT_MODEL = "google/vit-base-patch16-224"
DEFAULT_OUTPUT = Path("recognized_output.jpg")


def capture_from_webcam() -> Image.Image:
    """Try capturing a single RGB frame from the default Windows webcam."""
    cap = None
    try:
        for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
            candidate = cv2.VideoCapture(0, backend)
            if candidate.isOpened():
                cap = candidate
                break
            candidate.release()

        if cap is None:
            raise RuntimeError("Could not open default camera (index 0).")

        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError("Failed to read a frame from the camera.")

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return Image.fromarray(rgb)
    finally:
        if cap is not None:
            cap.release()


def select_image_via_explorer(initial_dir: Path | None = None) -> Path | None:
    """Open a native File Explorer dialog for the user to choose an image."""
    root = tk.Tk()
    try:
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askopenfilename(
            title="Select an image for recognition",
            initialdir=str(initial_dir or Path.cwd()),
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"),
                ("All files", "*.*"),
            ],
        )
        return Path(selected) if selected else None
    finally:
        root.destroy()


def classify_image(
    img: Image.Image,
    model_id: str = DEFAULT_MODEL,
    top_k: int = 5,
) -> list[tuple[str, float]]:
    """Run Vision Transformer image classification and return Top-K (label, score)."""
    import torch
    from transformers import ViTForImageClassification, ViTImageProcessorPil

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading model '{model_id}' on {device}...")
    processor = ViTImageProcessorPil.from_pretrained(model_id)
    model = ViTForImageClassification.from_pretrained(model_id).to(device)
    model.eval()

    inputs = processor(images=img, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits

    probs = torch.softmax(logits, dim=-1)[0]
    k = min(top_k, probs.shape[0])
    top_probs, top_indices = torch.topk(probs, k=k)

    results: list[tuple[str, float]] = []
    for prob, idx in zip(top_probs.tolist(), top_indices.tolist()):
        label = model.config.id2label[idx]
        results.append((label, float(prob)))
    return results


def detect_qr_codes(img: Image.Image) -> list[tuple[str, np.ndarray | None]]:
    """Detect and decode QR codes in a PIL RGB image using OpenCV."""
    bgr = cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)
    detector = cv2.QRCodeDetector()
    ok, decoded_list, points, _ = detector.detectAndDecodeMulti(bgr)

    found: list[tuple[str, np.ndarray | None]] = []
    if ok and decoded_list:
        for i, text in enumerate(decoded_list):
            if text:
                poly = points[i] if points is not None and i < len(points) else None
                found.append((text, poly))
    return found


def extract_text_if_available(img: Image.Image) -> str | None:
    """Run OCR with pytesseract if the Tesseract binary is installed."""
    tesseract_path = shutil.which("tesseract")
    if tesseract_path is None:
        default_win = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
        if default_win.exists():
            tesseract_path = str(default_win)

    if tesseract_path is None:
        return None

    try:
        import pytesseract

        pytesseract.pytesseract.tesseract_cmd = tesseract_path
        text = pytesseract.image_to_string(img).strip()
        return text or None
    except Exception:
        return None


def save_annotated_image(
    img: Image.Image,
    predictions: list[tuple[str, float]],
    qr_codes: list[tuple[str, np.ndarray | None]],
    out_path: Path,
) -> None:
    """Save a copy of the image annotated with the top label and QR boxes."""
    annotated = img.copy()
    draw = ImageDraw.Draw(annotated)
    font = ImageFont.load_default()

    # Draw QR bounding boxes
    for text, poly in qr_codes:
        if poly is not None and len(poly) >= 4:
            pts = [(float(x), float(y)) for x, y in poly]
            draw.polygon(pts, outline=(0, 200, 0), width=3)
            label_pos = (pts[0][0], max(0.0, pts[0][1] - 16))
            draw.text(label_pos, f"QR: {text}", fill=(0, 160, 0), font=font)

    # Draw top classification banner
    if predictions:
        top_label, top_score = predictions[0]
        banner_text = f"Top match: {top_label} ({top_score * 100:.1f}%)"
        bbox = draw.textbbox((10, 10), banner_text, font=font)
        pad = 6
        draw.rectangle(
            [bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad],
            fill=(20, 20, 20),
        )
        draw.text((10, 10), banner_text, fill=(255, 255, 255), font=font)

    annotated.save(out_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Recognize objects, QR codes, and text in an image."
    )
    parser.add_argument(
        "image",
        nargs="?",
        type=Path,
        help="Path to an image file. If omitted, opens File Explorer.",
    )
    parser.add_argument(
        "--webcam",
        action="store_true",
        help="Capture from the default webcam (falls back to File Explorer on failure).",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Hugging Face ViT model ID (default: {DEFAULT_MODEL}).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top image classification results to display (default: 5).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Where to save the annotated image (default: {DEFAULT_OUTPUT}).",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="Do not save an annotated output image.",
    )
    return parser.parse_args()


def load_input_image(args: argparse.Namespace) -> tuple[Image.Image, str] | None:
    if args.image is not None:
        if not args.image.exists():
            raise FileNotFoundError(f"Image not found: {args.image}")
        with Image.open(args.image) as opened:
            return opened.convert("RGB"), str(args.image.resolve())

    if args.webcam:
        try:
            return capture_from_webcam(), "webcam"
        except Exception as exc:
            print(f"Webcam capture failed ({exc}). Opening File Explorer instead...")

    selected = select_image_via_explorer(Path.cwd())
    if selected is None:
        print("No image selected. Exiting.")
        return None
    with Image.open(selected) as opened:
        return opened.convert("RGB"), str(selected.resolve())


def main() -> None:
    args = parse_args()
    loaded = load_input_image(args)
    if loaded is None:
        return

    img, source = loaded
    print(f"\nImage source : {source}")
    print(f"Dimensions   : {img.size[0]}x{img.size[1]} ({img.mode})\n")

    # 1. Image classification (ViT)
    predictions: list[tuple[str, float]] = []
    try:
        predictions = classify_image(img, model_id=args.model, top_k=args.top_k)
        print(f"Top-{len(predictions)} Image Recognition Results:")
        for rank, (label, score) in enumerate(predictions, start=1):
            bar = "#" * int(round(score * 20))
            print(f"  {rank}. {label:<40} {score * 100:5.1f}%  [{bar:<20}]")
    except Exception as exc:
        print(f"Image classification failed: {exc}")
        print(
            "Tip: The first run downloads the pretrained model from Hugging Face "
            "(requires internet access; subsequent runs use the local cache)."
        )

    # 2. QR code detection (OpenCV)
    qr_codes = detect_qr_codes(img)
    if qr_codes:
        print("\nDetected QR Code(s):")
        for idx, (text, _) in enumerate(qr_codes, start=1):
            print(f"  {idx}. {text}")

    # 3. Optional OCR (Tesseract)
    ocr_text = extract_text_if_available(img)
    if ocr_text:
        print("\nRecognized Text (OCR):")
        print(ocr_text)

    # 4. Save annotated output
    if not args.no_save:
        save_annotated_image(img, predictions, qr_codes, args.output)
        print(f"\nSaved annotated image to: {args.output.resolve()}")


if __name__ == "__main__":
    main()
