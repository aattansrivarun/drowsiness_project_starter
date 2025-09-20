import cv2
import os
import time

# Paths for saving datasets
BASE_DIR = "datasets/MRL"
OPEN_EYES_DIR = os.path.join(BASE_DIR, "openEyes")
CLOSED_EYES_DIR = os.path.join(BASE_DIR, "closedEyes")

os.makedirs(OPEN_EYES_DIR, exist_ok=True)
os.makedirs(CLOSED_EYES_DIR, exist_ok=True)

def capture_images(label="open", num_samples=100):
    """
    Capture images from webcam and save them into openEyes/closedEyes.
    label: "open" or "closed"
    num_samples: number of images to capture
    """
    cap = cv2.VideoCapture(0)  # Open webcam
    if not cap.isOpened():
        print("❌ Error: Webcam not detected")
        return

    count = 0
    save_path = OPEN_EYES_DIR if label == "open" else CLOSED_EYES_DIR
    print(f"📷 Capturing {num_samples} images for '{label}' eyes...")
    time.sleep(2)  # Wait before starting

    while count < num_samples:
        ret, frame = cap.read()
        if not ret:
            break

        # Convert to grayscale for simplicity
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # Save frame
        filename = os.path.join(save_path, f"{label}_{count}.jpg")
        cv2.imwrite(filename, gray)

        cv2.imshow("Capturing - Press Q to stop", frame)
        count += 1

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"✅ Saved {count} images to {save_path}")

if __name__ == "__main__":
    # Capture open eyes dataset
    capture_images("open", num_samples=50)

    # Wait and then capture closed eyes dataset
    input("👉 Press Enter when ready to capture closed eyes...")
    capture_images("closed", num_samples=50)
