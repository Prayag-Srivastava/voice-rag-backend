import re
import hashlib
from typing import List
from .base import Chunk

class MetadataAwareChunker:
    def __init__(self):
        self.strategy_name = "metadata_aware"
        self.topic_keywords = {
            "science": ["research", "study", "experiment", "biology", 
                       "chemistry", "physics", "scientific"],
            "history": ["war", "century", "historical", "ancient", 
                       "civilization", "empire", "founded"],
            "technology": ["computer", "software", "internet", "digital", 
                          "algorithm", "data", "system"],
            "health": ["disease", "treatment", "medical", "patient", 
                      "symptoms", "doctor", "health"],
            "geography": ["country", "city", "region", "population", 
                         "located", "capital", "area"],
        }

    def _detect_topic(self, text: str) -> str:
        text_lower = text.lower()
        topic_scores = {
            topic: sum(1 for kw in keywords if kw in text_lower)
            for topic, keywords in self.topic_keywords.items()
        }
        best = max(topic_scores, key=topic_scores.get)
        return best if topic_scores[best] > 0 else "general"

    def _detect_content_type(self, text: str) -> str:
        text_lower = text.lower()
        if any(p in text_lower for p in ["is defined as", "refers to", "means"]):
            return "definition"
        elif any(p in text_lower for p in ["because", "therefore", "as a result"]):
            return "explanatory"
        elif any(p in text_lower for p in ["in 1", "in 2", "was born", "founded in"]):
            return "factual"
        return "general"

    def chunk(
        self, 
        text: str, 
        source_id: str, 
        metadata: dict = {},
        query: str = None
    ) -> List[Chunk]:
        chunks = []
        paragraphs = [p.strip() for p in re.split(r'\n+', text) if p.strip()]

        if not paragraphs:
            paragraphs = [text]

        for idx, para in enumerate(paragraphs):
            if len(para.split()) < 15:
                continue

            chunk_id = hashlib.md5(
                f"{source_id}_{idx}_{self.strategy_name}".encode()
            ).hexdigest()

            chunks.append(Chunk(
                id=chunk_id,
                text=para,
                source_id=source_id,
                strategy=self.strategy_name,
                metadata={
                    **metadata,
                    "paragraph_index": idx,
                    "topic": self._detect_topic(para),
                    "content_type": self._detect_content_type(para),
                    "word_count": len(para.split()),
                    "query_context": query or ""
                },
                token_count=len(para.split())
            ))

        return chunks