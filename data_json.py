import os
import json
import torch
from torch.utils.data import Dataset
from PIL import Image

class EyeTrackingDatasetJSON(Dataset):
    def __init__(self, image_dir, json_path, transform=None):
        self.image_dir = image_dir
        self.transform = transform

        # Load JSON data
        with open(json_path, "r") as f:
            data = json.load(f)

        self.image_paths = []
        self.labels = []
        self.metadata = []

        # ✅ Correctly match your folder structure and JSON keys
        for group_key in ["TCImages", "TSImages"]:
            if group_key not in data:
                print(f"⚠️ Warning: '{group_key}' not found in JSON.")
                continue

            group_entries = data[group_key]
            for entry in group_entries:
                img_name = entry.get("File")
                if not img_name:
                    continue

                # ✅ Build correct full path
                img_path = os.path.join(image_dir, group_key, img_name)
                if not os.path.exists(img_path):
                    print(f"⚠️ Skipping missing image: {img_path}")
                    continue

                # ✅ Label: TC = Non-ASD (0), TS = ASD (1)
                label = 1 if "TS" in group_key else 0

                # ✅ Extract metadata safely
                age = float(entry.get("Age", 0)) if str(entry.get("Age")) not in ["NaN", "None", ""] else 0.0
                cars = float(entry.get("CARS", 0)) if str(entry.get("CARS")) not in ["NaN", "None", ""] else 0.0
                gender = 1.0 if entry.get("Gender", "M") == "M" else 0.0

                self.image_paths.append(img_path)
                self.labels.append(label)
                self.metadata.append([age, cars, gender])

        print(f"✅ Loaded {len(self.image_paths)} samples from JSON metadata.")

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img = Image.open(self.image_paths[idx]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        meta = torch.tensor(self.metadata[idx], dtype=torch.float32)
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return img, meta, label
