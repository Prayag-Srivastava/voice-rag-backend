import time
from typing import List, Dict, Any
from sentence_transformers import SentenceTransformer
import numpy as np

class ChunkAutopsy:
    """
    Token-level explanation of WHY a chunk was retrieved.
    Shows which words contributed most to the match.
    This makes RAG explainable — like showing your work.
    """

    def __init__(self):
        self.model = SentenceTransformer('all-MiniLM-L6-v2')

    def _get_word_contributions(
        self,
        query: str,
        chunk_text: str,
        top_n: int = 8
    ) -> List[Dict]:
        """
        For each word in chunk, compute how much it contributes
        to the similarity with the query.
        Uses leave-one-out scoring.
        """
        words = chunk_text.split()

        if len(words) < 3:
            return []

        # Baseline similarity (full chunk vs query)
        query_emb = self.model.encode([query], normalize_embeddings=True)
        chunk_emb = self.model.encode(
            [chunk_text], normalize_embeddings=True
        )
        baseline_sim = float(
            np.dot(query_emb[0], chunk_emb[0])
        )

        word_scores = []

        # For efficiency, only score every other word for long chunks
        step = 1 if len(words) <= 50 else 2

        for i in range(0, len(words), step):
            # Remove this word and measure similarity drop
            remaining = words[:i] + words[i+1:]
            if not remaining:
                continue

            remaining_text = " ".join(remaining)
            remaining_emb = self.model.encode(
                [remaining_text], normalize_embeddings=True
            )
            new_sim = float(
                np.dot(query_emb[0], remaining_emb[0])
            )

            contribution = baseline_sim - new_sim

            word_scores.append({
                "word": words[i],
                "position": i,
                "contribution": round(contribution, 4),
                "is_positive": contribution > 0
            })

        # Sort by absolute contribution
        word_scores.sort(
            key=lambda x: abs(x["contribution"]), reverse=True
        )

        return word_scores[:top_n]

    def analyze(
        self,
        query: str,
        chunks: List[Dict],
        top_chunks: int = 3
    ) -> Dict[str, Any]:
        """
        Run autopsy on top chunks
        Returns highlighted text with contribution scores
        """
        start = time.perf_counter()
        autopsies = []

        for chunk in chunks[:top_chunks]:
            text = chunk.get("text", "")

            word_contributions = self._get_word_contributions(
                query, text
            )

            # Build highlighted version
            top_words = set(
                w["word"].lower()
                for w in word_contributions[:5]
                if w["is_positive"]
            )

            words = text.split()
            highlighted_tokens = []

            for word in words:
                clean = word.lower().strip('.,!?";:')
                if clean in top_words:
                    highlighted_tokens.append({
                        "word": word,
                        "highlighted": True,
                        "contribution": next(
                            (
                                w["contribution"] 
                                for w in word_contributions 
                                if w["word"] == word
                            ),
                            0
                        )
                    })
                else:
                    highlighted_tokens.append({
                        "word": word,
                        "highlighted": False,
                        "contribution": 0
                    })

            autopsies.append({
                "chunk_text": text,
                "chunk_score": chunk.get("score", 0),
                "chunk_strategy": chunk.get("strategy", ""),
                "top_contributing_words": word_contributions[:8],
                "highlighted_tokens": highlighted_tokens,
                "baseline_similarity": chunk.get("score", 0)
            })

        return {
            "query": query,
            "autopsies": autopsies,
            "latency_ms": round(
                (time.perf_counter() - start) * 1000, 2
            )
        }