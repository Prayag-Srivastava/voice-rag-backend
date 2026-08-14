import time
from typing import List, Dict, Any
import numpy as np

class AdversarialTester:
    """
    Tries to break its own answer.
    
    1. Finds chunks that CONTRADICT the answer
    2. Simulates worst-case retrieval
    3. Gives a stability verdict
    
    This shows intellectual honesty — the system
    knows when it might be wrong.
    """

    def __init__(self, retriever, embedding_model):
        self.retriever = retriever
        self.model = embedding_model

    def _find_contradicting_chunks(
        self,
        answer: str,
        all_retrieved: List[Dict],
        top_k: int = 3
    ) -> List[Dict]:
        """
        Find chunks that semantically oppose the answer
        by searching for antonym/negation patterns
        """
        # Create negated version of answer for search
        negation_prefixes = [
            "It is not the case that ",
            "Contrary to the claim that ",
            "The opposite of "
        ]

        contradicting = []

        for prefix in negation_prefixes:
            negated_query = prefix + answer[:200]

            try:
                results = self.retriever.vector_store.search(
                    negated_query, top_k=2
                )
                contradicting.extend(results)
            except Exception:
                pass

        # Score how contradicting each chunk is
        if not contradicting:
            return []

        answer_emb = self.model.encode(
            [answer], normalize_embeddings=True
        )

        scored_contradictions = []
        for chunk in contradicting:
            chunk_emb = self.model.encode(
                [chunk["text"]], normalize_embeddings=True
            )
            # Low similarity to answer = more contradicting
            similarity = float(
                np.dot(answer_emb[0], chunk_emb[0])
            )
            contradiction_score = 1 - similarity

            scored_contradictions.append({
                **chunk,
                "contradiction_score": round(contradiction_score, 3),
                "similarity_to_answer": round(similarity, 3)
            })

        scored_contradictions.sort(
            key=lambda x: x["contradiction_score"], reverse=True
        )

        return scored_contradictions[:top_k]

    def _simulate_worst_case(
        self,
        query: str,
        correct_chunks: List[Dict]
    ) -> Dict:
        """
        What if we retrieved completely random/wrong chunks?
        Show what the answer would look like.
        """
        # Get results with very different query
        adversarial_queries = [
            f"Unrelated topic about {query.split()[0] if query.split() else 'random'}",
            "completely different subject matter",
        ]

        worst_results = []
        for aq in adversarial_queries:
            try:
                results = self.retriever.retrieve(aq, top_k=2)
                worst_results.extend(results.get("results", []))
            except Exception:
                pass

        return {
            "worst_case_chunks": worst_results[:2],
            "worst_case_preview": (
                worst_results[0]["text"][:200] 
                if worst_results else "No adversarial chunks found"
            )
        }

    def test(
        self,
        query: str,
        answer: str,
        retrieved_chunks: List[Dict]
    ) -> Dict[str, Any]:
        """
        Full adversarial test
        """
        start = time.perf_counter()

        # 1. Find contradictions
        contradictions = self._find_contradicting_chunks(
            answer, retrieved_chunks
        )

        # 2. Worst case simulation
        worst_case = self._simulate_worst_case(query, retrieved_chunks)

        # 3. Calculate answer robustness score
        if contradictions:
            max_contradiction = max(
                c["contradiction_score"] for c in contradictions
            )
        else:
            max_contradiction = 0.0

        robustness_score = 1 - (max_contradiction * 0.5)
        robustness_score = max(0.0, min(1.0, robustness_score))

        # 4. Verdict
        if robustness_score > 0.75:
            verdict = "ROBUST"
            verdict_color = "green"
            verdict_message = (
                "Answer appears stable. "
                "No strong contradicting evidence found."
            )
        elif robustness_score > 0.5:
            verdict = "MODERATE"
            verdict_color = "yellow"
            verdict_message = (
                "Some contradicting information exists. "
                "Answer may be partial."
            )
        else:
            verdict = "FRAGILE"
            verdict_color = "red"
            verdict_message = (
                "Significant contradicting evidence found. "
                "Verify this answer independently."
            )

        latency_ms = (time.perf_counter() - start) * 1000

        return {
            "verdict": verdict,
            "verdict_color": verdict_color,
            "verdict_message": verdict_message,
            "robustness_score": round(robustness_score, 3),
            "contradicting_chunks": contradictions,
            "worst_case": worst_case,
            "max_contradiction_score": round(max_contradiction, 3),
            "latency_ms": round(latency_ms, 2)
        }