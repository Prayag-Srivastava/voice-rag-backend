import time
from typing import List, Dict, Any
from .vector_store import VectorStore
from .bm25_retriever import BM25Retriever

class HybridRetriever:
    def __init__(
        self,
        vector_store: VectorStore,
        bm25_retriever: BM25Retriever,
        vector_weight: float = 0.7,
        bm25_weight: float = 0.3,
        rrf_k: int = 60
    ):
        self.vector_store = vector_store
        self.bm25 = bm25_retriever
        self.vector_weight = vector_weight
        self.bm25_weight = bm25_weight
        self.rrf_k = rrf_k

    def _rrf(
        self,
        vector_results: List[Dict],
        bm25_results: List[Dict]
    ) -> List[Dict]:
        scores = {}
        doc_map = {}

        for rank, result in enumerate(vector_results):
            doc_id = result["text"][:80]
            rrf_score = self.vector_weight * (
                1 / (self.rrf_k + rank + 1)
            )
            scores[doc_id] = scores.get(doc_id, 0) + rrf_score
            doc_map[doc_id] = {
                **result, "retrieval_type": "vector"
            }

        for rank, result in enumerate(bm25_results):
            doc_id = result["text"][:80]
            rrf_score = self.bm25_weight * (
                1 / (self.rrf_k + rank + 1)
            )
            scores[doc_id] = scores.get(doc_id, 0) + rrf_score
            if doc_id in doc_map:
                doc_map[doc_id]["retrieval_type"] = "hybrid"
            else:
                doc_map[doc_id] = {
                    **result, "retrieval_type": "bm25"
                }

        ranked = sorted(
            scores.items(), key=lambda x: x[1], reverse=True
        )

        results = []
        for doc_id, score in ranked:
            r = doc_map[doc_id].copy()
            r["score"] = score
            results.append(r)

        return results

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        vector_weight: float = None,
        bm25_weight: float = None,
        fetch_multiplier: int = 3
    ) -> Dict[str, Any]:
        # Allow dynamic weight override (from acoustic analysis)
        vw = vector_weight or self.vector_weight
        bw = bm25_weight or self.bm25_weight

        start = time.perf_counter()
        fetch_k = top_k * fetch_multiplier

        t1 = time.perf_counter()
        vector_results = self.vector_store.search(query, top_k=fetch_k)
        vector_latency = (time.perf_counter() - t1) * 1000

        t2 = time.perf_counter()
        bm25_results = self.bm25.search(query, top_k=fetch_k)
        bm25_latency = (time.perf_counter() - t2) * 1000

        combined = self._rrf(vector_results, bm25_results)

        total_latency = (time.perf_counter() - start) * 1000

        return {
            "results": combined[:top_k],
            "analytics": {
                "vector_count": len(vector_results),
                "bm25_count": len(bm25_results),
                "combined_count": len(combined),
                "vector_latency_ms": round(vector_latency, 2),
                "bm25_latency_ms": round(bm25_latency, 2),
                "total_retrieval_ms": round(total_latency, 2)
            }
        }