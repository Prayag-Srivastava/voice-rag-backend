import hashlib
from typing import List
from .base import Chunk

class SlidingWindowChunker:
    def __init__(self, window_size: int = 200, step_size: int = 50):
        self.window_size = window_size
        self.step_size = step_size
        self.strategy_name = "sliding_window"

    def chunk(self, text: str, source_id: str, metadata: dict = {}) -> List[Chunk]:
        words = text.split()
        chunks = []

        for i in range(0, max(1, len(words) - self.step_size), self.step_size):
            chunk_words = words[i: i + self.window_size]

            if len(chunk_words) < 20:
                continue

            chunk_text = " ".join(chunk_words)
            chunk_id = hashlib.md5(
                f"{source_id}_{i}_{self.strategy_name}".encode()
            ).hexdigest()

            chunks.append(Chunk(
                id=chunk_id,
                text=chunk_text,
                source_id=source_id,
                strategy=self.strategy_name,
                metadata={
                    **metadata,
                    "window_start": i,
                    "window_end": i + len(chunk_words),
                    "step_size": self.step_size
                },
                token_count=len(chunk_words)
            ))

        return chunks