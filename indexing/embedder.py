import torch
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
import numpy as np

device = "cuda" if torch.cuda.is_available() else "cpu"

model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")


def get_image_embedding(image_path):
    try:
        image = Image.open(image_path).convert("RGB")

        inputs = processor(images=image, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            features = model.get_image_features(**inputs)

        # 🔍 DEBUG
        print("DEBUG SHAPE:", features.shape)

        embedding = features[0].cpu().numpy()

        embedding = embedding / np.linalg.norm(embedding)

        return embedding

    except Exception as e:
        print(f"❌ Embedding failed for {image_path}: {e}")
        return None