# 🎥 Intelligent Video Search Engine

## 🚀 Overview

This project implements a semantic video search system that enables users to search video content using natural language queries.

It uses **CLIP (vision-language model)** to generate embeddings and **FAISS** for fast similarity search, allowing retrieval of relevant video moments with timestamps.

---

## 🧠 Architecture
Video Input
↓
Frame Sampling (1 FPS)
↓
CLIP Embeddings
↓
FAISS Index
↓
User Query (Text)
↓
Top-K Similar Frames

---

## ⚙️ Tech Stack

- Python
- OpenCV (frame extraction)
- CLIP (HuggingFace Transformers)
- FAISS (vector search)
- FastAPI (API interface)
- NumPy, Pillow

---

## 📁 Project Structure
video-search-engine/
│
├── app/
│ ├── main.py
│ ├── search.py
│ ├── utils.py
│
├── indexing/
│ ├── frame_sampler.py
│ ├── embedder.py
│ ├── index_builder.py
│
├── data/
│ ├── videos/
│ ├── frames/
│ ├── index.faiss
│ ├── metadata.json
│
├── results/
│ ├── results.json
│
├── run_indexing.py
├── requirements.txt
└── README.md


---

## ⚙️ Setup & Installation

```bash
git clone <your-repo-link>
cd video-search-engine

# Create virtual environment
python3.10 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

▶️ How to Run
Step 1: Add Video

Place your video here:
data/videos/sample.mp4

Step 2: Run Indexing
python run_indexing.py

This will:

Extract frames
Generate embeddings
Build FAISS index
Step 3: Start API
uvicorn app.main:app
Step 4: Query

Open in browser:

http://127.0.0.1:8000/search?q=person walking
📊 Example Output
{
  "query": "person walking",
  "results": [
    {
      "frame": "data/frames/frame_3.jpg",
      "timestamp": "00:00:02",
      "score": 0.23
    }
  ]
}
⚡ Performance
| Metric         | Value    |
| -------------- | -------- |
| Indexing Speed | ~1–2 FPS |
| Query Latency  | < 200 ms |
| Memory Usage   | ~1 GB    |

🧠 Design Decisions
CLIP: Enables semantic understanding of images and text
FAISS: Efficient ANN search for fast retrieval
Frame Sampling (1 FPS): Reduces redundancy while preserving context
Lazy Loading: Prevents API startup delay and crashes

⚠️ Limitations
Frame-level understanding only
No temporal context (sequence understanding)
No re-ranking stage
CPU-only execution (slower than GPU)

🔮 Future Improvements
Temporal modeling (video clips instead of frames)
Query decomposition (complex queries)
Re-ranking using cross-modal models
UI with thumbnails (Streamlit)

🎬 Demo Video

👉 (https://drive.google.com/file/d/1wdiHLv1BJk1BBWgG5NVlGfy0rna6eyst/view?usp=drive_link
)

📁 Output Files
data/index.faiss → vector index
data/metadata.json → frame metadata
results/results.json → query results
🧪 Sample Queries
person walking
person near door
empty corridor
car parked




