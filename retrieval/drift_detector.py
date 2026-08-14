import time
from typing import List, Dict, Any

class DriftDetector:
    """
    Detects retrieval instability — does rephrasing the same
    question give the same results?

    A high drift score means the answer is fragile and depends
    on exact wording. A low drift score means the answer is robust.
    """

    def __init__(self, retriever):
        self.retriever = retriever

    def _chunk_overlap(
        self,
        results_a: List[Dict],
        results_b: List[Dict]
    ) -> float:
        """Calculate overlap between two result sets"""
        texts_a = set(r["text"][:100] for r in results_a)
        texts_b = set(r["text"][:100] for r in results_b)

        if not texts_a or not texts_b:
            return 0.0

        intersection = len(texts_a & texts_b)
        union = len(texts_a | texts_b)
        return intersection / union if union > 0 else 0.0

    def detect(
        self,
        original_query: str,
        paraphrases: List[str],
        top_k: int = 5
    ) -> Dict[str, Any]:
        """
        Run retrieval on original + all paraphrases
        Measure how consistent results are
        """
        start = time.perf_counter()

        # Retrieve for original
        original_result = self.retriever.retrieve(
            original_query, top_k=top_k
        )
        original_chunks = original_result["results"]

        # Retrieve for each paraphrase
        paraphrase_results = []
        overlaps = []

        for para in paraphrases:
            result = self.retriever.retrieve(para, top_k=top_k)
            chunks = result["results"]
            paraphrase_results.append(chunks)

            overlap = self._chunk_overlap(original_chunks, chunks)
            overlaps.append(overlap)

        # Calculate stability score (1 = perfectly stable, 0 = completely different)
        avg_overlap = sum(overlaps) / len(overlaps) if overlaps else 0
        stability_score = avg_overlap

        # Drift score is inverse of stability
        drift_score = 1 - stability_score

        # Classify
        if stability_score > 0.7:
            stability_label = "HIGH"
            stability_color = "green"
            message = (
                "This answer is robust — consistent across "
                "different phrasings of your question."
            )
        elif stability_score > 0.4:
            stability_label = "MEDIUM"
            stability_color = "yellow"
            message = (
                "This answer is moderately stable. "
                "Consider rephrasing if unsatisfied."
            )
        else:
            stability_label = "LOW"
            stability_color = "red"
            message = (
                "Warning: This answer is sensitive to wording. "
                "The retrieved content varies significantly "
                "across phrasings."
            )

        latency_ms = (time.perf_counter() - start) * 1000

        return {
            "stability_score": round(stability_score, 3),
            "drift_score": round(drift_score, 3),
            "stability_label": stability_label,
            "stability_color": stability_color,
            "message": message,
            "per_paraphrase_overlap": [
                {
                    "paraphrase": p,
                    "overlap": round(o, 3)
                }
                for p, o in zip(paraphrases, overlaps)
            ],
            "latency_ms": round(latency_ms, 2)
        }