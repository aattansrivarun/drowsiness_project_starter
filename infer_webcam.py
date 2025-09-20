import cv2
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import os
from utils.audio_alert import play_alert_sound

MODEL_PATH = "drowsiness_model.pth"

# Check if model exists
if not os.path.exists(MODEL_PATH):
    print("❌ Model file not found! Please train the model first by running:")
    print("   python train.py")
    exit()

# Define transformations (only ToTensor + Normalize, since we handle resizing ourselves)
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

# Load model
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))
model.eval()
print("✅ Model loaded successfully!")

# Webcam setup
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Could not access webcam")
    exit()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert OpenCV BGR → RGB
    face = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Resize to 64x64
    face = cv2.resize(face, (64, 64))

    # Convert NumPy → PIL for transforms
    face = Image.fromarray(face)

    # Apply transform and add batch dimension
    face = transform(face).unsqueeze(0)

    # Prediction
    with torch.no_grad():
        outputs = model(face)
        _, predicted = torch.max(outputs, 1)

    label = "Open Eyes" if predicted.item() == 1 else "Closed Eyes"

    # Show result
    color = (0, 255, 0) if label == "Open Eyes" else (0, 0, 255)
    cv2.putText(frame, label, (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)

    cv2.imshow("Drowsiness Detection", frame)

    # Trigger alert if closed eyes
    if label == "Closed Eyes":
        play_alert_sound()

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
print("👋 Exiting the webcam feed.")
