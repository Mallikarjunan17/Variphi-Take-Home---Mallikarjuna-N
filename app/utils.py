import os
import json
import numpy as np
from datetime import datetime

# -------------------------------
# 📌 Time Formatting
# -------------------------------

def format_time(seconds):
    """
    Convert seconds → HH:MM:SS format
    """
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)

    return f"{h:02d}:{m:02d}:{s:02d}"


# -------------------------------
# 📌 Embedding Normalization
# -------------------------------

def normalize_vector(vec):
    """
    Normalize vector for cosine similarity
    """
    norm = np.linalg.norm(vec)

    if norm == 0:
        return vec

    return vec / norm


# -------------------------------
# 📌 JSON Save Utility
# -------------------------------

def save_json(data, filepath):
    """
    Save results to JSON file
    """
    os.makedirs(os.path.dirname(filepath), exist_ok=True)

    with open(filepath, "w") as f:
        json.dump(data, f, indent=2)


# -------------------------------
# 📌 JSON Load Utility
# -------------------------------

def load_json(filepath):
    """
    Load JSON safely
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"{filepath} not found")

    with open(filepath, "r") as f:
        return json.load(f)


# -------------------------------
# 📌 Logging Utility
# -------------------------------

def log(message):
    """
    Print timestamped logs
    """
    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {message}")


# -------------------------------
# 📌 File Validation
# -------------------------------

def validate_file(path):
    """
    Check if file exists
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"{path} does not exist")


# -------------------------------
# 📌 Directory Creation
# -------------------------------

def ensure_dir(path):
    """
    Create directory if not exists
    """
    os.makedirs(path, exist_ok=True)


# -------------------------------
# 📌 Top-K Filtering (Optional)
# -------------------------------

def filter_results_by_time(results, start=None, end=None):
    """
    Filter results between time range (in seconds)
    """
    filtered = []

    for r in results:
        t = r.get("timestamp_sec", None)

        if t is None:
            continue

        if start is not None and t < start:
            continue

        if end is not None and t > end:
            continue

        filtered.append(r)

    return filtered