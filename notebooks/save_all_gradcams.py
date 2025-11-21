# save_all_gradcams.py
import os, sys
import pandas as pd
from PIL import Image
import numpy as np
import torch
import torchvision.transforms as transforms
import cv2

# ----------------------------
# Setup paths and imports
# ----------------------------
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from train import CustomResNet
from data_json import EyeTrackingDatasetJSON  # ✅ JSON-based dataset class

# ----------------------------
# Define image transform
# ----------------------------
# ----------------------------
# Load dataset (fixed)
# ----------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

dataset = EyeTrackingDatasetJSON(
    image_dir="C:/Users/CHAITRIKA/Autism-predicting-system/data/Images",   # 👈 main image folder
    json_path="C:/Users/CHAITRIKA/Autism-predicting-system/data/Metadata/data.json", # 👈 JSON metadata file
    transform=transform
)

print(f"✅ Loaded {len(dataset)} samples from dataset")


# ----------------------------
# Load model
# ----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

base_model = torch.hub.load('pytorch/vision', 'resnet18', weights=None)
model = CustomResNet(base_model)
model.load_state_dict(torch.load(
    "C:/Users/CHAITRIKA/Autism-predicting-system/asd_classifier_cnn.pth",
    map_location=device
))
model.to(device)
model.eval()
print("✅ Model loaded successfully")

# ----------------------------
# GradCAM Class Definition
# ----------------------------
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self._register_hooks()

    def _register_hooks(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate_cam(self, input_tensor, target_class=None):
        output = self.model(input_tensor)
        if target_class is None:
            target_class = output.argmax(dim=1).item()

        self.model.zero_grad()
        loss = output[0, target_class]
        loss.backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)

        cam = cam.squeeze().cpu().numpy()
        cam = cv2.resize(cam, (input_tensor.size(2), input_tensor.size(3)))
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, target_class

# ----------------------------
# GradCAM generation loop
# ----------------------------
os.makedirs("gradcam", exist_ok=True)
rows = []

target_layer = model.base_model[-2]
gc = GradCAM(model, target_layer)

for img_path, label in zip(dataset.image_paths, dataset.labels):
    try:
        img = Image.open(img_path).convert('RGB')
        input_tensor = transform(img).unsqueeze(0).to(device)
        cam, pred_class = gc.generate_cam(input_tensor)

        # Create heatmap
        heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
        img_np = np.array(img.resize((224, 224)))[:, :, ::-1]
        overlay = cv2.addWeighted(img_np, 0.6, heatmap, 0.4, 0)

        # Save overlay
        outname = os.path.splitext(os.path.basename(img_path))[0] + "_cam.png"
        outpath = os.path.abspath(os.path.join("gradcam", outname))
        cv2.imwrite(outpath, overlay)

        # Add metadata if available
        age = getattr(dataset, "age_map", {}).get(os.path.basename(img_path), None)
        cars = getattr(dataset, "cars_map", {}).get(os.path.basename(img_path), None)

        rows.append({
            'image_path': img_path,
            'label': label,
            'predicted_class': pred_class,
            'age': age,
            'cars': cars,
            'cam_path': outpath
        })

    except Exception as e:
        print(f"⚠️ Error processing {img_path}: {e}")

# Save Grad-CAM index file
df = pd.DataFrame(rows)
df.to_csv("gradcam/gradcam_index.csv", index=False)
print("✅ Saved Grad-CAM index to gradcam/gradcam_index.csv")
