from pathlib import Path
import tkinter as tk
from tkinter import filedialog
import cv2
from PIL import Image

out_path = Path("webcam_test.jpg")


def capture_from_webcam() -> Image.Image:
    cap = None
    try:
        # Try common Windows camera backends in order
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


def select_sample_image() -> Path | None:
    root = tk.Tk()
    try:
        root.withdraw()
        root.attributes("-topmost", True)
        selected = filedialog.askopenfilename(
            title="Select a sample image",
            filetypes=[
                ("Image files", "*.jpg *.jpeg *.png *.bmp *.webp *.tif *.tiff"),
                ("All files", "*.*"),
            ],
        )
        return Path(selected) if selected else None
    finally:
        root.destroy()


def main() -> None:
    try:
        img = capture_from_webcam()
        source = "webcam"
    except Exception as exc:
        print(f"Camera capture failed: {exc}")
        print("Opening File Explorer to select a sample image instead...")
        sample_path = select_sample_image()
        if sample_path is None:
            print("No image selected. Exiting.")
            return
        with Image.open(sample_path) as opened:
            img = opened.convert("RGB")
        source = str(sample_path)

    img.save(out_path)
    print(
        f"Success! Saved {out_path.resolve()} from {source} "
        f"with size={img.size} and mode={img.mode}"
    )


if __name__ == "__main__":
    main()