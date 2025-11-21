import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import cv2
import os
import matplotlib.pyplot as plt
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from train import CustomResNet

# -------------------------
# GradCAM Class
# -------------------------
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

# -------------------------
# Load Model
# -------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
base_model = torch.hub.load('pytorch/vision', 'resnet18', weights=None)
model = CustomResNet(base_model)
model.load_state_dict(torch.load("../model/asd_classifier_cnn.pth", map_location=device))
model.to(device)
model.eval()

# Target layer (last conv block)
target_layer = model.base_model[-2]
grad_cam = GradCAM(model, target_layer)

# -------------------------
# Transform
# -------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# -------------------------
# Function: Generate Grad-CAM Overlay with Labels
# -------------------------
def generate_overlay_with_text(image_path):
    img = Image.open(image_path).convert('RGB')
    input_tensor = transform(img).unsqueeze(0).to(device)
    cam, pred_class = grad_cam.generate_cam(input_tensor)

    label_map = {0: "Non-ASD", 1: "ASD"}
    prediction = label_map[pred_class]

    # Heatmap overlay
    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    img_np = np.array(img.resize((224, 224)))[:, :, ::-1]
    overlay = cv2.addWeighted(img_np, 0.6, heatmap, 0.4, 0)

    # Add text label
    text_color = (0, 255, 0) if prediction == "Non-ASD" else (0, 0, 255)
    cv2.putText(overlay, f"Predicted: {prediction}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, text_color, 2, cv2.LINE_AA)
    cv2.putText(overlay, "Attention Focus Areas", (10, 210),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return overlay, prediction

# -------------------------
# Example Images
# -------------------------
asd_img_path = "../data/Images/TSImages/TS001_11.png"     # ASD example
non_asd_img_path = "../data/Images/TCImages/TC001_39.png"  # Non-ASD example

# Generate labeled overlays
asd_overlay, asd_pred = generate_overlay_with_text(asd_img_path)
non_asd_overlay, non_asd_pred = generate_overlay_with_text(non_asd_img_path)

# -------------------------
# Combine and Save Side-by-Side
# -------------------------
combined = np.hstack((non_asd_overlay, asd_overlay))
os.makedirs("gradcam_comparison", exist_ok=True)
save_path = "gradcam_comparison/asd_vs_nonasd_labeled.png"
cv2.imwrite(save_path, combined)

# Display using matplotlib
plt.figure(figsize=(10, 5))
plt.imshow(cv2.cvtColor(combined, cv2.COLOR_BGR2RGB))
plt.axis("off")
plt.title("Grad-CAM Comparison: Non-ASD vs ASD")
plt.show()

print(f"✅ Saved labeled Grad-CAM comparison to: {save_path}")
