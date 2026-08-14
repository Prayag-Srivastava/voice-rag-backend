import numpy as np
import time
from typing import List, Dict, Any

class QueryCartography:
    """
    Builds a 2D map of all queries asked.
    Shows WHERE in knowledge space your RAG is strong vs weak.
    Visually stunning for judge demos.
    """

    def __init__(self, embedding_model):
        self.model = embedding_model
        self.query_history = []

    def add_query(
        self,
        query: str,
        confidence: float,
        success: bool,
        latency_ms: float,
        topic: str = "general"
    ):
        self.query_history.append({
            "query": query,
            "confidence": confidence,
            "success": success,
            "latency_ms": latency_ms,
            "topic": topic,
            "timestamp": time.time()
        })

    def get_map(self) -> Dict[str, Any]:
        """Generate 2D coordinates for all queries using UMAP"""
        if len(self.query_history) < 3:
            return {
                "points": [],
                "message": "Need at least 3 queries to generate map"
            }

        try:
            import umap

            queries = [q["query"] for q in self.query_history]
            embeddings = self.model.encode(
                queries, normalize_embeddings=True
            )

            reducer = umap.UMAP(
                n_components=2,
                random_state=42,
                n_neighbors=min(5, len(queries) - 1)
            )
            coords_2d = reducer.fit_transform(embeddings)

            points = []
            for i, entry in enumerate(self.query_history):
                points.append({
                    "x": float(coords_2d[i, 0]),
                    "y": float(coords_2d[i, 1]),
                    "query": entry["query"],
                    "confidence": entry["confidence"],
                    "success": entry["success"],
                    "latency_ms": entry["latency_ms"],
                    "topic": entry["topic"],
                    "color": (
                        "#a6e3a1" if entry["confidence"] > 0.6
                        else "#f38ba8" if entry["confidence"] < 0.3
                        else "#f9e2af"
                    )
                })

            return {
                "points": points,
                "total_queries": len(points),
                "strong_regions": len(
                    [p for p in points if p["confidence"] > 0.6]
                ),
                "weak_regions": len(
                    [p for p in points if p["confidence"] < 0.3]
                )
            }

        except Exception as e:
            return {
                "points": [],
                "error": str(e),
                "message": "Map generation failed"
            }