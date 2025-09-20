import torch
from torchvision import transforms, models
from PIL import Image
import torch.nn as nn

MODEL_PATH = "runs/vit-mrl/model.pth"

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.5], [0.5])
])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = models.resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
model.eval()

def predict(image_path):
    img = Image.open(image_path).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(tensor)
        _, pred = torch.max(outputs, 1)
    return "drowsy" if pred.item() == 1 else "alert"

if __name__ == "__main__":
    test_img = "datasets/MRL/openEyes/sample.jpg"  # change this
    print("Prediction:", predict(test_img))
