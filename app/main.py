from fastapi import FastAPI
from app.search import search
from app.utils import save_json, log
from datetime import datetime

import os
os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import torch
torch.set_num_threads(1)

device = "cpu"
app = FastAPI()

os.makedirs("results", exist_ok=True)


@app.get("/search")
def query_video(q: str, top_k: int = 5):
    log(f"Received query: {q}")

    try:
        results = search(q, top_k)

        output = {
            "query": q,
            "results": results,
            "time": str(datetime.now())
        }

        save_json(output, "results/results.json")

        log("Search successful")

        return output

    except Exception as e:
        log(f"Error: {e}")
        return {"error": str(e)}