import time
import pickle
import os
import numpy as np
from typing import List, Dict, Any

class BM25Retriever:
    def __init__(self, index_path: str = "./bm25_index.pkl"):
        self.index_path = index_path
        self.bm25 = None
        self.chunks = []

    def _tokenize(self, text: str) -> List[str]:
        return text.lower().split()

    def build_index(self, chunks):
        from rank_bm25 import BM25Okapi
        print("Building BM25 index...")
        self.chunks = chunks
        tokenized = [self._tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(tokenized)

        with open(self.index_path, 'wb') as f:
            pickle.dump({
                'bm25': self.bm25,
                'chunks': self.chunks
            }, f)
        print(f"BM25 index built: {len(chunks)} chunks")

    def load_index(self) -> bool:
        if not os.path.exists(self.index_path):
            return False
        with open(self.index_path, 'rb') as f:
            data = pickle.load(f)
        self.bm25 = data['bm25']
        self.chunks = data['chunks']
        print(f"BM25 loaded: {len(self.chunks)} chunks")
        return True

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if not self.bm25:
            return []

        start = time.perf_counter()
        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)

        # Use numpy argpartition for O(n) top-k instead of full sort O(n log n)
        # Much faster on 240K chunks
        if top_k >= len(scores):
            top_indices = np.argsort(scores)[::-1]
        else:
            top_indices = np.argpartition(scores, -top_k)[-top_k:]
            top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        latency_ms = (time.perf_counter() - start) * 1000

        results = []
        for idx in top_indices:
            if scores[idx] > 0:
                chunk = self.chunks[idx]
                results.append({
                    "text": chunk.text,
                    "metadata": chunk.metadata,
                    "score": float(scores[idx]),
                    "source_id": chunk.source_id,
                    "strategy": chunk.strategy,
                    "retrieval_latency_ms": latency_ms,
                    "retrieval_type": "bm25"
                })

        return results