import numpy as np
from indexing.frame_sampler import sample_frames
from indexing.embedder import get_image_embedding
from indexing.index_builder import build_index
from app.utils import log
from tqdm import tqdm
import os

video_path = "data/videos/sample.mp4"
frame_dir = "data/frames"

embeddings = []
metadata = []

# ✅ Check video exists
if not os.path.exists(video_path):
    raise Exception(f"❌ Video not found at {video_path}")

log("Starting indexing pipeline...")

frame_count = 0
success_count = 0

for frame_path, timestamp in tqdm(sample_frames(video_path, frame_dir)):
    frame_count += 1

    try:
        emb = get_image_embedding(frame_path)

        # ✅ Ensure embedding is valid
        if emb is None or len(emb) == 0:
            log(f"Skipping invalid embedding: {frame_path}")
            continue

        embeddings.append(emb)
        metadata.append({
            "frame": frame_path,
            "timestamp": float(timestamp)
        })

        success_count += 1

    except Exception as e:
        log(f"Error processing {frame_path}: {e}")

# ✅ DEBUG INFO
log(f"Total frames processed: {frame_count}")
log(f"Successful embeddings: {success_count}")

# ❌ Prevent FAISS crash
if len(embeddings) == 0:
    raise Exception("❌ No embeddings generated. Fix embedder.py before proceeding.")

# ✅ Convert properly
embeddings = np.array(embeddings).astype("float32")

# Final check
if len(embeddings.shape) != 2:
    raise Exception(f"❌ Invalid embedding shape: {embeddings.shape}")

build_index(embeddings, metadata)

log("✅ Indexing complete!")