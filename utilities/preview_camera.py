import argparse

import cv2
import numpy as np

# Default indices; use --top and --wrist if your overhead and wrist cameras are swapped
TOP_INDEX = 2
WRIST_INDEX = 1
WIDTH, HEIGHT, FPS = 640, 480, 30
WINDOW_TITLE = "SO-101 Camera Alignment (Press 'q' or ESC to quit)"


def has_cv2_gui() -> bool:
    """Return False when OpenCV is built without HighGUI support (opencv-python-headless)."""
    for line in cv2.getBuildInformation().splitlines():
        stripped = line.strip()
        if stripped.startswith("GUI:"):
            return not stripped.endswith("NONE")
    return True


def open_camera(index: int, name: str) -> cv2.VideoCapture:
    # Try DirectShow first (fast startup on Windows); fall back to default backend if needed
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(index)

    if cap.isOpened():
        # Set MJPG first so two USB cameras on one USB controller don't saturate USB 2.0 bandwidth
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FPS, FPS)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[{name}] Opened camera index {index} ({actual_w}x{actual_h})")
    else:
        print(f"[{name}] Could not open camera index {index} — check USB connection or camera index.")
    return cap


def annotate(frame: np.ndarray, label: str) -> np.ndarray:
    h, w = frame.shape[:2]
    # Draw center crosshair for alignment
    cv2.line(frame, (w // 2 - 20, h // 2), (w // 2 + 20, h // 2), (0, 255, 0), 1)
    cv2.line(frame, (w // 2, h // 2 - 20), (w // 2, h // 2 + 20), (0, 255, 0), 1)
    cv2.putText(frame, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
    return frame


def blank_frame(label: str) -> np.ndarray:
    img = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    cv2.putText(img, f"{label} - No Signal", (40, HEIGHT // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
    return img


def read_combined_frame(cap_top: cv2.VideoCapture, cap_wrist: cv2.VideoCapture) -> np.ndarray:
    ret_t, frame_t = cap_top.read() if cap_top.isOpened() else (False, None)
    ret_w, frame_w = cap_wrist.read() if cap_wrist.isOpened() else (False, None)

    left = (
        annotate(cv2.resize(frame_t, (WIDTH, HEIGHT)), f"Top (Index {TOP_INDEX})")
        if ret_t and frame_t is not None
        else blank_frame(f"Top ({TOP_INDEX})")
    )
    right = (
        annotate(cv2.resize(frame_w, (WIDTH, HEIGHT)), f"Wrist (Index {WRIST_INDEX})")
        if ret_w and frame_w is not None
        else blank_frame(f"Wrist ({WRIST_INDEX})")
    )
    return cv2.hconcat([left, right])


def run_tk_preview(cap_top: cv2.VideoCapture, cap_wrist: cv2.VideoCapture) -> None:
    """Display live preview via Tkinter so it works with lerobot's opencv-python-headless."""
    import tkinter as tk

    try:
        from PIL import Image, ImageTk
        use_pil = True
    except ImportError:
        use_pil = False

    root = tk.Tk()
    root.title(WINDOW_TITLE)
    root.resizable(False, False)

    label = tk.Label(root, bg="black")
    label.pack()

    running = True
    after_id = None

    def stop(*_args) -> None:
        nonlocal running, after_id
        if not running:
            return
        running = False
        if after_id is not None:
            try:
                root.after_cancel(after_id)
            except tk.TclError:
                pass
        root.quit()

    root.protocol("WM_DELETE_WINDOW", stop)
    root.bind("<KeyPress-q>", stop)
    root.bind("<KeyPress-Q>", stop)
    root.bind("<Escape>", stop)

    def update_frame() -> None:
        nonlocal after_id
        if not running:
            return
        combined_bgr = read_combined_frame(cap_top, cap_wrist)
        rgb = cv2.cvtColor(combined_bgr, cv2.COLOR_BGR2RGB)
        if use_pil:
            photo = ImageTk.PhotoImage(image=Image.fromarray(rgb))
        else:
            h, w = rgb.shape[:2]
            header = f"P6\n{w} {h}\n255\n".encode("ascii")
            photo = tk.PhotoImage(
                width=w,
                height=h,
                data=header + np.ascontiguousarray(rgb).tobytes(),
                format="PPM",
            )
        label.configure(image=photo)
        label.image = photo  # Keep reference to avoid garbage collection
        if running:
            after_id = root.after(15, update_frame)

    try:
        update_frame()
        root.mainloop()
    finally:
        try:
            root.destroy()
        except tk.TclError:
            pass


def run_cv2_preview(cap_top: cv2.VideoCapture, cap_wrist: cv2.VideoCapture) -> None:
    while True:
        combined = read_combined_frame(cap_top, cap_wrist)
        cv2.imshow(WINDOW_TITLE, combined)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break


def main() -> None:
    global TOP_INDEX, WRIST_INDEX
    parser = argparse.ArgumentParser(description="Show both cameras side by side")
    parser.add_argument("--top", type=int, default=TOP_INDEX, help="Index of the overhead camera")
    parser.add_argument("--wrist", type=int, default=WRIST_INDEX, help="Index of the wrist camera")
    args = parser.parse_args()
    TOP_INDEX, WRIST_INDEX = args.top, args.wrist

    cap_top = open_camera(TOP_INDEX, "Top")
    cap_wrist = open_camera(WRIST_INDEX, "Wrist")

    print("Press 'q' or 'ESC' in the video window (or close the window) to quit.")
    try:
        if has_cv2_gui():
            try:
                run_cv2_preview(cap_top, cap_wrist)
            except cv2.error:
                run_tk_preview(cap_top, cap_wrist)
        else:
            run_tk_preview(cap_top, cap_wrist)
    except KeyboardInterrupt:
        pass
    finally:
        cap_top.release()
        cap_wrist.release()
        if has_cv2_gui():
            try:
                cv2.destroyAllWindows()
            except cv2.error:
                pass


if __name__ == "__main__":
    main()