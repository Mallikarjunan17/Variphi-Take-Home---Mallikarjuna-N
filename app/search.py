import faiss
import json
import torch
import numpy as np
from transformers import CLIPProcessor, CLIPModel
from app.utils import format_time, normalize_vector
import os

device = "cuda" if torch.cuda.is_available() else "cpu"

# 🔴 DO NOT load at top
model = None
processor = None
index = None
metadata = None


def load_resources():
    global model, processor, index, metadata

    # Load model only once
    if model is None:
        print("🔄 Loading CLIP model...")
        model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device)
        processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

    # Load FAISS index
    if index is None:
        if not os.path.exists("data/index.faiss"):
            raise Exception("❌ index.faiss not found")
        print("🔄 Loading FAISS index...")
        index = faiss.read_index("data/index.faiss")

    # Load metadata
    if metadata is None:
        print("🔄 Loading metadata...")
        with open("data/metadata.json") as f:
            metadata = json.load(f)


def encode_text(query):
    inputs = processor(text=[query], return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        text_features = model.get_text_features(**inputs)

    emb = text_features[0].cpu().numpy()
    emb = normalize_vector(emb)

    return emb.reshape(1, -1).astype("float32")


def search(query, top_k=5):
    load_resources()  # ✅ FIX: load only when needed

    query_emb = encode_text(query)

    D, I = index.search(query_emb, top_k)

    results = []

    for i, idx in enumerate(I[0]):
        item = metadata[idx]

        results.append({
            "frame": item["frame"],
            "timestamp": format_time(item["timestamp"]),
            "score": float(D[0][i])
        })

    return results