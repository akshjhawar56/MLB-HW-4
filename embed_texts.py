"""embed_texts.py: embed each business description with approved pretrained models (run once, locally).

Models are loaded from Hugging Face at the pinned revisions listed in HW4_handout.md and run on this
machine. Each description (company name already replaced by "the Company") is cut into chunks of about
CHUNK words; each chunk is embedded, the chunk vectors are averaged and re-normalised.
The model only reads the company's own filing text: it is never asked about a named company.
Output: cache/emb_<model>.npy, rows aligned with cache/texts.parquet.
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(HERE, "cache")
CHUNK, MAX_CHUNKS = 180, 6
MODELS = {
    "bge": ("BAAI/bge-base-en-v1.5", "70e8c52057794ed37381f7da00a03097927500a7", ""),
    "mpnet": ("sentence-transformers/all-mpnet-base-v2", "5681fe04da6e48e851d5dd1af673670cdb299753", ""),
    "gte": ("thenlper/gte-base", "7cb59c7765dcf58720e0e63bdbbf8c10cbba8668", ""),
    "e5": ("intfloat/e5-large-v2", "b322e09026e4ea05f42beadf4d661fb4e101d311", "passage: "),
}


def chunks(text):
    w = text.split()
    out = [" ".join(w[i:i + CHUNK]) for i in range(0, len(w), CHUNK)][:MAX_CHUNKS]
    return out or [""]


def main(names):
    import torch
    from sentence_transformers import SentenceTransformer
    torch.manual_seed(0)
    texts = pd.read_parquet(os.path.join(CACHE, "texts.parquet"))
    pieces, owner = [], []
    for i, t in enumerate(texts.text):
        for c in chunks(t):
            pieces.append(c)
            owner.append(i)
    owner = np.array(owner)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for name in names:
        repo, rev, prefix = MODELS[name]
        model = SentenceTransformer(repo, revision=rev, device=device)
        model.max_seq_length = min(model.max_seq_length or 512, 512)
        E = model.encode([prefix + p for p in pieces], batch_size=16, normalize_embeddings=True,
                         show_progress_bar=False, convert_to_numpy=True).astype(np.float64)
        D = np.zeros((len(texts), E.shape[1]))
        np.add.at(D, owner, E)
        D /= np.linalg.norm(D, axis=1, keepdims=True)
        np.save(os.path.join(CACHE, f"emb_{name}.npy"), D.astype(np.float32))
        print(name, D.shape, flush=True)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main(sys.argv[1:] or ["bge", "mpnet", "gte"])
