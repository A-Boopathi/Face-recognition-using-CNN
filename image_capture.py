import cv2
import os
from datetime import datetime
from picamera2 import Picamera2
import time

# =============================================
# CHANGE THIS to the name of the person you're photographing
# Example: "jaryd", "alice", "bob"
# Each person needs their own folder in dataset/
PERSON_NAME = "jaryd"
# =============================================

def create_folder(name):
    """Create dataset/name folder if it doesn't exist."""
    person_folder = os.path.join("dataset", name)
    os.makedirs(person_folder, exist_ok=True)
    return person_folder


def capture_photos(name):
    folder      = create_folder(name)
    photo_count = 0

    # Count already existing photos so numbering continues
    existing = [f for f in os.listdir(folder) if f.endswith(".jpg")]
    photo_count = len(existing)
    print(f"[INFO] Found {photo_count} existing photos for '{name}'.")

    # ── Start PiCamera2 ──────────────────────────────────────────────
    picam2 = Picamera2()
    picam2.configure(picam2.create_preview_configuration(
        main={"format": "RGB888", "size": (640, 480)}
    ))
    picam2.start()
    time.sleep(2)   # warm-up — avoids dark/blurry first frames

    print(f"\n[INFO] Camera ready. Capturing photos for '{name}'.")
    print("─────────────────────────────────────────────")
    print("  SPACE  →  Save photo")
    print("  Q      →  Quit and finish")
    print("─────────────────────────────────────────────")
    print("  Tips for good CNN accuracy:")
    print("  • Look straight, left, right, up, down")
    print("  • Vary distance: close (1ft), medium (3ft), far (5ft)")
    print("  • Try different lighting conditions")
    print("  • Aim for 60-80 photos per person")
    print("─────────────────────────────────────────────\n")

    session_count = 0   # photos taken in THIS session only

    while True:
        frame = picam2.capture_array()

        # picamera2 RGB888 → BGR for correct OpenCV color display
        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        # Show photo count on screen
        display = frame_bgr.copy()
        cv2.putText(display,
                    f"Person: {name}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 255, 0), 2)
        cv2.putText(display,
                    f"Photos saved: {photo_count}  (this session: {session_count})",
                    (10, 62), cv2.FONT_HERSHEY_SIMPLEX,
                    0.65, (0, 255, 255), 2)
        cv2.putText(display,
                    "SPACE = save photo  |  Q = quit",
                    (10, display.shape[0] - 15),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (200, 200, 200), 1)

        cv2.imshow("Image Capture - SPACE to save, Q to quit", display)

        key = cv2.waitKey(1) & 0xFF

        # ── SPACE: save current frame ────────────────────────────────
        if key == ord(" "):
            photo_count   += 1
            session_count += 1
            timestamp      = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            filename       = f"{name}_{timestamp}.jpg"
            filepath       = os.path.join(folder, filename)
            cv2.imwrite(filepath, frame_bgr)
            print(f"  [SAVED] Photo {photo_count}: {filename}")

        # ── Q: quit ─────────────────────────────────────────────────
        elif key == ord("q"):
            break

    cv2.destroyAllWindows()
    picam2.stop()

    print(f"\n[DONE] {session_count} new photos saved to '{folder}/'")
    print(f"[INFO] Total photos for '{name}': {photo_count}")

    if photo_count < 50:
        print(f"[WARN] Only {photo_count} photos — recommend at least 60 for good accuracy.")
    else:
        print(f"[OK]   Dataset size is good for CNN training.")


if __name__ == "__main__":
    capture_photos(PERSON_NAME)
