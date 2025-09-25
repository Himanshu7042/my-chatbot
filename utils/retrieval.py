import faiss
import numpy as np
import pickle
from typing import List, Tuple

class VectorStore:
    def __init__(self, dim: int):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)  # dot product (cosine if normalized)
        self.texts = []  # store original chunks

    def add(self, embeddings: np.ndarray, chunks: List[str]):
        self.index.add(embeddings)
        self.texts.extend(chunks)

    def save(self, path_index: str, path_texts: str):
        faiss.write_index(self.index, path_index)
        with open(path_texts, "wb") as f:
            pickle.dump(self.texts, f)

    @classmethod
    def load(cls, path_index: str, path_texts: str):
        idx = faiss.read_index(path_index)
        vs = cls(idx.d)
        vs.index = idx
        with open(path_texts, "rb") as f:
            vs.texts = pickle.load(f)
        return vs

    def query(self, emb: np.ndarray, top_k: int = 5) -> List[Tuple[str, float]]:
        D, I = self.index.search(emb, top_k)
        results = []
        for idx_list, dist_list in zip(I, D):
            for idx_i, score in zip(idx_list, dist_list):
                results.append((self.texts[idx_i], float(score)))
        return results
