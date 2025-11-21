# realtime.py
import cv2
import torch
from torchvision import models, transforms
from torch.nn import functional as F
import numpy as np

# ---------------------------
# Paths & Device
# ---------------------------
model_path = "model/asd_classifier_cnn.pth"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------------------
# Transform
# ---------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ---------------------------
# Load Model
# ---------------------------
model = models.resnet18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, 2)
model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()

# ---------------------------
# Grad-CAM Class
# ---------------------------
class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None
        self.hook_layers()

    def hook_layers(self):
        def forward_hook(module, input, output):
            self.activations = output.detach()
        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()
        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def __call__(self, x, class_idx=None):
        outputs = self.model(x)
        if class_idx is None:
            class_idx = torch.argmax(outputs, dim=1).item()
        loss = outputs[0, class_idx]
        self.model.zero_grad()
        loss.backward()

        weights = torch.mean(self.gradients, dim=(1,2))
        cam = torch.sum(weights[:, None, None] * self.activations, dim=0)
        cam = F.relu(cam)
        cam = cam.cpu().numpy()
        cam = np.nan_to_num(cam)
        cam = np.squeeze(cam)
        cam = (cam - np.min(cam)) / (np.max(cam) - np.min(cam) + 1e-8)
        cam = cv2.resize(cam, (224, 224))
        return cam, class_idx

# ---------------------------
# Initialize Grad-CAM
# ---------------------------
grad_cam = GradCAM(model, model.layer4[-1])
class_names = ['Non-ASD', 'ASD']

# ---------------------------
# Start Webcam
# ---------------------------
cap = cv2.VideoCapture(0)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Convert BGR to RGB and preprocess
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (224, 224))
    input_tensor = transform(img_resized).unsqueeze(0).to(device)

    # Get Grad-CAM and prediction
    cam, class_idx = grad_cam(input_tensor)
    label = class_names[class_idx]

    # Overlay heatmap
    cam_uint8 = np.uint8(255 * cam)
    heatmap = cv2.applyColorMap(cam_uint8, cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(cv2.resize(frame, (224, 224)), 0.6, heatmap, 0.4, 0)

    # Put label text
    cv2.putText(overlay, f'Pred: {label}', (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    # Show
    cv2.imshow("ASD Grad-CAM Realtime", overlay)

    # Quit on 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
