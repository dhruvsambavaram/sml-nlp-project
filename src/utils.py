import os
import numpy as np


def save_embeddings(embeddings, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.save(path, embeddings)
    print(f"Embeddings saved at: {path}")


def load_embeddings(path):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Embeddings file not found at: {path}") 
    
    print(f"Loading embeddings from: {path}")
    return np.load(path)


def embeddings_exist(path):
    return os.path.exists(path)