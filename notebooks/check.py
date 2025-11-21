import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data_json import EyeTrackingDatasetJSON
from torchvision import transforms

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

dataset = EyeTrackingDatasetJSON(
    image_dir="C:/Users/CHAITRIKA/Autism-predicting-system/data/Images",
    json_path="C:/Users/CHAITRIKA/Autism-predicting-system/data/Metadata/data.json",
    transform=transform
)

print(f"✅ Dataset length: {len(dataset)}")
print("Example path:", dataset.image_paths[0] if len(dataset) > 0 else "None")
