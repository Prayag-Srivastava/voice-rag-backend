import time
from typing import List, Dict, Any
from groq import Groq

class ChunkTournament:
    """
    Pairwise LLM re-ranking — chunks compete head to head.
    Winner is the chunk that best answers the query.
    
    This improves answer quality significantly over
    pure cosine similarity ranking.
    """

    def __init__(self, groq_api_key: str, model: str = "llama-3.1-8b-instant"):
        self.client = Groq(api_key=groq_api_key)
        self.model = model

    def _compare_chunks(
        self,
        query: str,
        chunk_a: Dict,
        chunk_b: Dict
    ) -> str:
        """
        Ask LLM: which chunk better answers this query?
        Returns "A" or "B"
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a relevance judge. Given a question "
                            "and two text passages, reply with ONLY 'A' or "
                            "'B' — whichever passage better answers the question. "
                            "No explanation, just A or B."
                        )
                    },
                    {
                        "role": "user",
                        "content": (
                            f"Question: {query}\n\n"
                            f"Passage A: {chunk_a['text'][:400]}\n\n"
                            f"Passage B: {chunk_b['text'][:400]}\n\n"
                            f"Which passage better answers the question? A or B:"
                        )
                    }
                ],
                max_tokens=5,
                temperature=0.0
            )

            winner = response.choices[0].message.content.strip().upper()
            return "A" if "A" in winner else "B"

        except Exception:
            # Fallback to score-based comparison
            return "A" if chunk_a.get("score", 0) >= chunk_b.get("score", 0) else "B"

    def run_tournament(
        self,
        query: str,
        chunks: List[Dict],
        max_chunks: int = 6
    ) -> Dict[str, Any]:
        """
        Run elimination tournament on top chunks.
        For speed, limit to max_chunks and use round-robin scoring.
        """
        start = time.perf_counter()

        # Only tournament top chunks for speed
        candidates = chunks[:max_chunks]

        if len(candidates) <= 1:
            return {
                "ranked_chunks": candidates,
                "tournament_log": [],
                "latency_ms": 0
            }

        # Score each chunk against others
        win_counts = {i: 0 for i in range(len(candidates))}
        tournament_log = []

        # Round robin — each pair competes once
        for i in range(len(candidates)):
            for j in range(i + 1, len(candidates)):
                winner_label = self._compare_chunks(
                    query, candidates[i], candidates[j]
                )

                if winner_label == "A":
                    win_counts[i] += 1
                    tournament_log.append({
                        "match": f"Chunk {i+1} vs Chunk {j+1}",
                        "winner": f"Chunk {i+1}",
                        "winner_preview": candidates[i]["text"][:100]
                    })
                else:
                    win_counts[j] += 1
                    tournament_log.append({
                        "match": f"Chunk {i+1} vs Chunk {j+1}",
                        "winner": f"Chunk {j+1}",
                        "winner_preview": candidates[j]["text"][:100]
                    })

        # Sort by wins
        ranked_indices = sorted(
            win_counts.keys(),
            key=lambda i: win_counts[i],
            reverse=True
        )

        ranked_chunks = []
        for idx in ranked_indices:
            chunk = candidates[idx].copy()
            chunk["tournament_wins"] = win_counts[idx]
            chunk["tournament_rank"] = ranked_indices.index(idx) + 1
            ranked_chunks.append(chunk)

        # Add back non-tournament chunks at the end
        remaining = chunks[max_chunks:]
        ranked_chunks.extend(remaining)

        latency_ms = (time.perf_counter() - start) * 1000

        return {
            "ranked_chunks": ranked_chunks,
            "tournament_log": tournament_log,
            "total_matches": len(tournament_log),
            "latency_ms": round(latency_ms, 2)
        }