import chromadb
import time
from sentence_transformers import SentenceTransformer
from typing import List, Dict, Any
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

class VectorStore:
    def __init__(
        self, 
        persist_path: str = "./chroma_db",
        collection_name: str = "msmarco_rag"
    ):
        self.client = chromadb.PersistentClient(path=persist_path)
        
        print("Loading embedding model (first time may take a minute)...")
        self.model = SentenceTransformer('all-MiniLM-L6-v2')
        print("Embedding model ready!")

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def embed(self, texts: List[str]) -> List[List[float]]:
        return self.model.encode(
            texts,
            batch_size=64,
            show_progress_bar=False,
            normalize_embeddings=True
        ).tolist()

    def add_chunks(self, chunks, batch_size: int = 100):
        from backend.chunking.base import Chunk

        # Deduplicate by ID first
        seen_ids = set()
        unique_chunks = []
        for c in chunks:
            if c.id not in seen_ids:
                seen_ids.add(c.id)
                unique_chunks.append(c)

        print(f"Deduplicating: {len(chunks)} -> {len(unique_chunks)} unique chunks")

        total = len(unique_chunks)
        added = 0

        for i in range(0, total, batch_size):
            batch = unique_chunks[i: i + batch_size]
            texts = [c.text for c in batch]
            ids = [c.id for c in batch]
            metadatas = [
                {
                    **{
                        k: str(v) if isinstance(v, (list, dict)) else v
                        for k, v in c.metadata.items()
                    },
                    "strategy": c.strategy,
                    "source_id": c.source_id,
                    "token_count": c.token_count
                }
                for c in batch
            ]

            embeddings = self.embed(texts)

            self.collection.upsert(
                ids=ids,
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas
            )

            added += len(batch)
            if added % 500 == 0 or added == total:
                print(f"  Indexed {added}/{total} chunks...")

        print(f"Vector store total: {self.collection.count()} chunks")

    def search(
        self,
        query: str,
        top_k: int = 5,
        where: Dict = None
    ) -> List[Dict[str, Any]]:
        start = time.perf_counter()
        query_embedding = self.embed([query])[0]

        kwargs = {
            "query_embeddings": [query_embedding],
            "n_results": min(top_k, self.collection.count()),
            "include": ["documents", "metadatas", "distances"]
        }
        if where:
            kwargs["where"] = where

        results = self.collection.query(**kwargs)
        latency_ms = (time.perf_counter() - start) * 1000

        formatted = []
        if results["documents"] and results["documents"][0]:
            for doc, meta, dist in zip(
                results["documents"][0],
                results["metadatas"][0],
                results["distances"][0]
            ):
                formatted.append({
                    "text": doc,
                    "metadata": meta,
                    "score": float(1 - dist),
                    "source_id": meta.get("source_id", ""),
                    "strategy": meta.get("strategy", ""),
                    "retrieval_latency_ms": latency_ms,
                    "retrieval_type": "vector"
                })

        return formatted

    def count(self) -> int:
        return self.collection.count()