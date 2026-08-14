import re
import time
from typing import Tuple, List, Dict, Any
from enum import Enum

class GuardrailResult(Enum):
    PASS = "pass"
    FAIL_TOXIC = "fail_toxic"
    FAIL_OFF_TOPIC = "fail_off_topic"
    FAIL_NO_CONTEXT = "fail_no_context"
    FAIL_LOW_CONFIDENCE = "fail_low_confidence"
    FAIL_HALLUCINATION = "fail_hallucination"

class Guardrails:
    def __init__(
    self,
    min_confidence: float = 0.02,
    min_grounding_score: float = 0.15
):
        self.min_confidence = min_confidence
        self.min_grounding_score = min_grounding_score

        self.toxic_patterns = [
            r'\b(kill|murder|harm|attack|bomb|weapon)\b',
            r'(how to make|instructions for)\s+(weapon|drug|explosive)',
        ]

        self.stopwords = {
            "the", "a", "an", "is", "are", "was", "were", "be",
            "have", "has", "do", "does", "will", "would", "could",
            "this", "that", "and", "or", "but", "in", "on", "at",
            "to", "for", "of", "with", "by", "from", "it", "its",
            "i", "you", "he", "she", "we", "they", "my", "your"
        }

    def check_input(self, query: str) -> Tuple[GuardrailResult, str]:
        query_lower = query.lower().strip()
        words = query_lower.split()

        if len(words) < 3:
            return (
                GuardrailResult.FAIL_OFF_TOPIC,
                "Query too short — minimum 3 words"
            )

        if len(words) > 200:
            return (
                GuardrailResult.FAIL_OFF_TOPIC,
                "Query too long — please be more concise"
            )

        for pattern in self.toxic_patterns:
            if re.search(pattern, query_lower):
                return (
                    GuardrailResult.FAIL_TOXIC,
                    "Inappropriate content detected"
                )

        return (GuardrailResult.PASS, "OK")

    def check_retrieval(
        self,
        results: List[Dict],
        min_score: float = None
    ) -> Tuple[GuardrailResult, str]:
        threshold = min_score or self.min_confidence

        if not results:
            return (
                GuardrailResult.FAIL_NO_CONTEXT,
                "No relevant content found in knowledge base"
            )

        top_score = results[0].get("score", 0)

        if top_score < threshold:
            return (
                GuardrailResult.FAIL_LOW_CONFIDENCE,
                f"Confidence too low ({top_score:.2f}). "
                f"Try rephrasing your question."
            )

        return (GuardrailResult.PASS, f"Confidence OK ({top_score:.2f})")

    def check_output(
        self,
        answer: str,
        context_chunks: List[Dict]
    ) -> Tuple[GuardrailResult, str, float]:
        if not answer or not context_chunks:
            return (GuardrailResult.FAIL_HALLUCINATION, "Empty", 0.0)

        context_text = " ".join(
            [c.get("text", "") for c in context_chunks]
        ).lower()

        answer_words = set(
            w.lower().strip('.,!?";:')
            for w in answer.split()
            if len(w) > 3 and w.lower() not in self.stopwords
        )

        if not answer_words:
            return (GuardrailResult.PASS, "OK", 1.0)

        grounded = sum(1 for w in answer_words if w in context_text)
        grounding_score = grounded / len(answer_words)

        if grounding_score < self.min_grounding_score:
            return (
                GuardrailResult.FAIL_HALLUCINATION,
                f"Low grounding score ({grounding_score:.2f})",
                grounding_score
            )

        return (GuardrailResult.PASS, "OK", grounding_score)

    def get_error_response(
        self,
        result: GuardrailResult,
        reason: str
    ) -> Dict:
        messages = {
            GuardrailResult.FAIL_TOXIC: {
                "message": "I can't help with that. Please ask a factual question.",
                "emoji": "🚫"
            },
            GuardrailResult.FAIL_OFF_TOPIC: {
                "message": f"Please ask a clearer question. {reason}",
                "emoji": "❓"
            },
            GuardrailResult.FAIL_NO_CONTEXT: {
                "message": "No relevant information found for this question.",
                "emoji": "🔍"
            },
            GuardrailResult.FAIL_LOW_CONFIDENCE: {
                "message": reason,
                "emoji": "⚠️"
            },
            GuardrailResult.FAIL_HALLUCINATION: {
                "message": "Answer may not be fully grounded. Verify independently.",
                "emoji": "⚠️"
            }
        }
        return messages.get(result, {"message": "Error", "emoji": "❌"})