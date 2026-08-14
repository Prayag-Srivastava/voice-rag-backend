import time
import asyncio
import traceback
from typing import Dict, Any, List, Optional
from groq import Groq
from backend.guardrails.guardrails import Guardrails, GuardrailResult
from backend.retrieval.hybrid import HybridRetriever
from backend.retrieval.drift_detector import DriftDetector
from backend.retrieval.chunk_tournament import ChunkTournament
from backend.explainability.chunk_autopsy import ChunkAutopsy
from backend.explainability.adversarial_tester import AdversarialTester
from backend.analytics.latency_tracker import LatencyTracker
from backend.analytics.cartography import QueryCartography
from backend.audio_intelligence.query_reformulator import QueryReformulator


class RAGHarness:
    def __init__(
        self,
        retriever: HybridRetriever,
        guardrails: Guardrails,
        latency_tracker: LatencyTracker,
        cartography: QueryCartography,
        groq_api_key: str,
        top_k: int = 5,
        max_retries: int = 2
    ):
        self.retriever = retriever
        self.guardrails = guardrails
        self.tracker = latency_tracker
        self.cartography = cartography
        self.groq_client = Groq(api_key=groq_api_key)
        self.top_k = top_k
        self.max_retries = max_retries

        # Initialize unique feature modules
        self.drift_detector = DriftDetector(retriever)
        self.tournament = ChunkTournament(groq_api_key)
        self.autopsy = ChunkAutopsy()
        self.reformulator = QueryReformulator(groq_api_key)

        # Share embedding model to avoid loading twice
        self.embedding_model = retriever.vector_store.model
        self.adversarial = AdversarialTester(
            retriever, self.embedding_model
        )

        self.system_prompt = """You are a precise factual assistant.
Answer ONLY using the provided context.
If context is insufficient, say "I don't have enough information."

Format:
ANSWER: [2-4 sentence answer]
CONFIDENCE: [high/medium/low]
SOURCE_HINT: [key phrase from context that helped most]"""

    def _parse_output(self, raw: str) -> Dict:
        result = {
            "answer": raw,
            "confidence": "medium",
            "source_hint": ""
        }
        for line in raw.strip().split('\n'):
            if line.startswith("ANSWER:"):
                result["answer"] = line.replace("ANSWER:", "").strip()
            elif line.startswith("CONFIDENCE:"):
                conf = line.replace("CONFIDENCE:", "").strip().lower()
                result["confidence"] = (
                    conf if conf in ["high", "medium", "low"] else "medium"
                )
            elif line.startswith("SOURCE_HINT:"):
                result["source_hint"] = line.replace(
                    "SOURCE_HINT:", ""
                ).strip()
        return result

    def _build_context(self, results: List[Dict]) -> str:
        parts = []
        for i, r in enumerate(results[:self.top_k], 1):
            # Trim each chunk to max 500 chars to avoid context overflow
            text = r['text'][:500]
            parts.append(
                f"[Source {i} | {r.get('strategy','')} | "
                f"Score: {r.get('score',0):.3f}]\n{text}"
            )
        return "\n\n---\n\n".join(parts)

    async def _generate(
        self,
        query: str,
        context: str,
        answer_style: str = "balanced",
        attempt: int = 0
    ) -> Dict:
        try:
            start = time.perf_counter()

            style_instruction = {
                "simple_detailed": "Use simple language. Be thorough.",
                "concise_precise": "Be very concise. Facts only.",
                "thorough": "Provide a comprehensive answer.",
                "balanced": "Be clear and informative."
            }.get(answer_style, "Be clear and informative.")

            response = self.groq_client.chat.completions.create(
                model="llama-3.1-8b-instant",
                messages=[
                    {
                        "role": "system",
                        "content": self.system_prompt + f"\n\nStyle: {style_instruction}"
                    },
                    {
                        "role": "user",
                        "content": f"Context:\n{context}\n\nQuestion: {query}"
                    }
                ],
                max_tokens=300,
                temperature=0.1
            )

            latency_ms = (time.perf_counter() - start) * 1000
            raw = response.choices[0].message.content
            parsed = self._parse_output(raw)

            return {
                "success": True,
                **parsed,
                "llm_latency_ms": round(latency_ms, 2),
                "attempt": attempt + 1
            }

        except Exception as e:
            
            print(f"\n=== LLM GENERATION ERROR (attempt {attempt + 1}) ===")
            print(f"Error type: {type(e).__name__}")
            print(f"Error message: {str(e)}")
            traceback.print_exc()
            print("=" * 50)

            if attempt < self.max_retries:
                await asyncio.sleep(0.3 * (attempt + 1))
                return await self._generate(
                    query, context, answer_style, attempt + 1
                )
            
            return {
                "success": False,
                "answer": f"Error generating response: {str(e)[:200]}",
                "error": str(e),
                "attempt": attempt + 1
            }

    async def run(
        self,
        query: str,
        transcript_latency_ms: float = 0,
        acoustic_modifiers: Dict = None,
        audio_bytes: bytes = None,
        run_unique_features: bool = True
    ) -> Dict[str, Any]:
        pipeline_start = time.perf_counter()
        stages = {}
        modifiers = acoustic_modifiers or {}

        # ── STAGE 1: Input Guardrail ─────────────────────────
        t = time.perf_counter()
        input_result, input_reason = self.guardrails.check_input(query)
        stages["input_guardrail_ms"] = round(
            (time.perf_counter() - t) * 1000, 2
        )

        if input_result != GuardrailResult.PASS:
            total_ms = (time.perf_counter() - pipeline_start) * 1000
            self.tracker.record(total_ms, success=False)
            err = self.guardrails.get_error_response(
                input_result, input_reason
            )
            return {
                "success": False,
                "blocked_by": input_result.value,
                **err,
                "query": query,
                "latency": {
                    "transcript_ms": transcript_latency_ms,
                    "total_ms": round(total_ms, 2),
                    **stages
                }
            }

        # ── STAGE 2: Query Reformulation ─────────────────────
        # ── STAGE 2: Query Reformulation (only if unique features enabled) ─
        if run_unique_features:
            t = time.perf_counter()
            reformulation = self.reformulator.reformulate(query)
            paraphrases = reformulation["paraphrases"]
            stages["reformulation_ms"] = round(
                (time.perf_counter() - t) * 1000, 2
            )
        else:
            reformulation = {"original": query, "paraphrases": [], "all_queries": [query]}
            paraphrases = []
            stages["reformulation_ms"] = 0  

        # ── STAGE 3: Retrieval with Acoustic Modifiers ───────
        t = time.perf_counter()

        # Apply acoustic modifiers to retrieval weights
        vw = modifiers.get("vector_weight", 0.7)
        bw = modifiers.get("bm25_weight", 0.3)
        top_k_mult = modifiers.get("top_k_multiplier", 1.0)
        effective_top_k = max(3, int(self.top_k * top_k_mult))

        retrieval_output = self.retriever.retrieve(
            query,
            top_k=effective_top_k,
            vector_weight=vw,
            bm25_weight=bw
        )
        retrieved_results = retrieval_output["results"]
        stages["retrieval_ms"] = round(
            (time.perf_counter() - t) * 1000, 2
        )

        # ── STAGE 4: Retrieval Guardrail ─────────────────────
        t = time.perf_counter()
        adj = modifiers.get("confidence_threshold_adjustment", 0.0)
        ret_result, ret_reason = self.guardrails.check_retrieval(
            retrieved_results,
            min_score=self.guardrails.min_confidence + adj
        )
        stages["retrieval_guardrail_ms"] = round(
            (time.perf_counter() - t) * 1000, 2
        )

        if ret_result != GuardrailResult.PASS:
            total_ms = (time.perf_counter() - pipeline_start) * 1000
            self.tracker.record(total_ms, success=False)
            err = self.guardrails.get_error_response(
                ret_result, ret_reason
            )
            return {
                "success": False,
                "blocked_by": ret_result.value,
                **err,
                "query": query,
                "partial_sources": retrieved_results,
                "latency": {
                    "transcript_ms": transcript_latency_ms,
                    "total_ms": round(total_ms, 2),
                    **stages
                }
            }

        # ── STAGE 5: Unique Features (parallel where possible) ─
        unique_features = {}

        if run_unique_features:
            # Drift Detection
            t = time.perf_counter()
            drift = self.drift_detector.detect(
                query, paraphrases, top_k=self.top_k
            )
            unique_features["drift_detection"] = drift
            stages["drift_ms"] = round(
                (time.perf_counter() - t) * 1000, 2
            )

            # Chunk Tournament (re-ranking)
            t = time.perf_counter()
            tournament_result = self.tournament.run_tournament(
                query, retrieved_results, max_chunks=4
            )
            retrieved_results = tournament_result["ranked_chunks"]
            unique_features["tournament"] = {
                "log": tournament_result["tournament_log"],
                "total_matches": tournament_result["total_matches"]
            }
            stages["tournament_ms"] = round(
                (time.perf_counter() - t) * 1000, 2
            )

        # ── STAGE 6: Generation ───────────────────────────────
        context = self._build_context(retrieved_results)
        answer_style = modifiers.get("answer_style", "balanced")

        t = time.perf_counter()
        generation = await self._generate(query, context, answer_style)
        stages["generation_ms"] = round(
            (time.perf_counter() - t) * 1000, 2
        )

        if not generation["success"]:
            total_ms = (time.perf_counter() - pipeline_start) * 1000
            self.tracker.record(total_ms, success=False)
            return {
                "success": False,
                "message": generation["answer"],
                "query": query,
                "latency": {"total_ms": round(total_ms, 2), **stages}
            }

        # ── STAGE 7: Output Guardrail ─────────────────────────
        t = time.perf_counter()
        out_result, out_reason, grounding_score = (
            self.guardrails.check_output(
                generation["answer"], retrieved_results
            )
        )
        stages["output_guardrail_ms"] = round(
            (time.perf_counter() - t) * 1000, 2
        )

        # ── STAGE 8: Explainability ───────────────────────────
        if run_unique_features:
            # Chunk Autopsy
            t = time.perf_counter()
            autopsy = self.autopsy.analyze(
                query, retrieved_results, top_chunks=3
            )
            unique_features["chunk_autopsy"] = autopsy
            stages["autopsy_ms"] = round(
                (time.perf_counter() - t) * 1000, 2
            )

            # Adversarial Test
            t = time.perf_counter()
            adversarial = self.adversarial.test(
                query, generation["answer"], retrieved_results
            )
            unique_features["adversarial"] = adversarial
            stages["adversarial_ms"] = round(
                (time.perf_counter() - t) * 1000, 2
            )

        total_ms = (time.perf_counter() - pipeline_start) * 1000
        self.tracker.record(total_ms, success=True)

        # Update cartography
        confidence_val = {
            "high": 0.9, "medium": 0.6, "low": 0.3
        }.get(generation.get("confidence", "medium"), 0.6)

        self.cartography.add_query(
            query=query,
            confidence=confidence_val,
            success=True,
            latency_ms=total_ms
        )

        return {
            "success": True,
            "query": query,
            "answer": generation["answer"],
            "confidence": generation["confidence"],
            "source_hint": generation.get("source_hint", ""),
            "grounding_score": round(grounding_score, 3),
            "hallucination_warning": out_result != GuardrailResult.PASS,
            "sources": [
                {
                    "text": r["text"][:300],
                    "full_text": r["text"],
                    "strategy": r.get("strategy", ""),
                    "score": round(r.get("score", 0), 4),
                    "retrieval_type": r.get("retrieval_type", "vector"),
                    "tournament_rank": r.get("tournament_rank", None),
                    "tournament_wins": r.get("tournament_wins", None)
                }
                for r in retrieved_results[:self.top_k]
            ],
            "unique_features": unique_features,
            "acoustic_modifiers": modifiers,
            "reformulation": reformulation,
            "latency": {
                "transcript_ms": transcript_latency_ms,
                "total_ms": round(total_ms, 2),
                **stages,
                **retrieval_output["analytics"]
            }
        }