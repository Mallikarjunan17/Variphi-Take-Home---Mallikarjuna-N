import faiss
import numpy as np
import json
import os

def build_index(embeddings, metadata, save_path="data"):
    os.makedirs(save_path, exist_ok=True)

    embeddings = np.array(embeddings).astype("float32")

    dim = embeddings.shape[1]

    index = faiss.IndexFlatIP(dim)  # cosine similarity

    index.add(embeddings)

    faiss.write_index(index, f"{save_path}/index.faiss")

    np.save(f"{save_path}/embeddings.npy", embeddings)

    with open(f"{save_path}/metadata.json", "w") as f:
        json.dump(metadata, f, indent=2)

    print("Index built successfully")