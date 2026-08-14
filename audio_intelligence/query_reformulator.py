import time
from typing import List, Dict
from groq import Groq

class QueryReformulator:
    """
    Generates multiple paraphrases of the query.
    Used for:
    1. Drift detection (are results stable across phrasings?)
    2. Multi-query retrieval (retrieve for all phrasings, merge)
    """

    def __init__(self, groq_api_key: str, model: str = "llama-3.1-8b-instant"):
        self.client = Groq(api_key=groq_api_key)
        self.model = model

    def reformulate(self, query: str) -> Dict:
        """Generate 3 paraphrases of the query"""
        start = time.perf_counter()

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "You are a query reformulation engine. "
                            "Given a question, generate exactly 3 alternative "
                            "phrasings that ask the same thing differently. "
                            "Return ONLY the 3 questions, one per line, "
                            "numbered 1. 2. 3. Nothing else."
                        )
                    },
                    {
                        "role": "user",
                        "content": f"Original query: {query}"
                    }
                ],
                max_tokens=150,
                temperature=0.7
            )

            raw = response.choices[0].message.content
            lines = [
                line.strip() 
                for line in raw.strip().split('\n') 
                if line.strip()
            ]

            paraphrases = []
            for line in lines:
                # Remove numbering like "1." "2." etc
                cleaned = line
                for prefix in ["1.", "2.", "3.", "1)", "2)", "3)"]:
                    if line.startswith(prefix):
                        cleaned = line[len(prefix):].strip()
                        break
                if cleaned:
                    paraphrases.append(cleaned)

            # Ensure we have exactly 3
            paraphrases = paraphrases[:3]
            while len(paraphrases) < 3:
                paraphrases.append(query)

            return {
                "original": query,
                "paraphrases": paraphrases,
                "all_queries": [query] + paraphrases,
                "latency_ms": (time.perf_counter() - start) * 1000,
                "success": True
            }

        except Exception as e:
            return {
                "original": query,
                "paraphrases": [query, query, query],
                "all_queries": [query, query, query, query],
                "latency_ms": (time.perf_counter() - start) * 1000,
                "success": False,
                "error": str(e)
            }