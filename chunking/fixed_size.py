import hashlib
from typing import List
from .base import Chunk

class FixedSizeChunker:
    def __init__(self, chunk_size: int = 256, overlap: int = 32):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.strategy_name = "fixed_size"

    def chunk(self, text: str, source_id: str, metadata: dict = {}) -> List[Chunk]:
        words = text.split()
        chunks = []
        step = self.chunk_size - self.overlap

        for i in range(0, len(words), step):
            chunk_words = words[i: i + self.chunk_size]
            chunk_text = " ".join(chunk_words)

            if len(chunk_words) < 10:
                continue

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
                    "chunk_index": i // step,
                    "word_start": i,
                    "word_end": i + len(chunk_words),
                    "overlap_tokens": self.overlap
                },
                token_count=len(chunk_words)
            ))

        return chunks