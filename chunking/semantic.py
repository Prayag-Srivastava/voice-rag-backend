import re
import hashlib
from typing import List
from .base import Chunk

class SemanticChunker:
    def __init__(self, max_chunk_size: int = 400, min_chunk_size: int = 50):
        self.max_chunk_size = max_chunk_size
        self.min_chunk_size = min_chunk_size
        self.strategy_name = "semantic"

    def _split_sentences(self, text: str) -> List[str]:
        text = re.sub(r'Mr\.', 'Mr', text)
        text = re.sub(r'Dr\.', 'Dr', text)
        text = re.sub(r'Mrs\.', 'Mrs', text)
        sentences = re.split(r'(?<=[.!?])\s+', text)
        return [s.strip() for s in sentences if s.strip()]

    def _split_paragraphs(self, text: str) -> List[str]:
        paragraphs = re.split(r'\n\s*\n', text)
        return [p.strip() for p in paragraphs if p.strip()]

    def chunk(self, text: str, source_id: str, metadata: dict = {}) -> List[Chunk]:
        chunks = []
        paragraphs = self._split_paragraphs(text)
        current_chunk_sentences = []
        current_size = 0
        chunk_index = 0

        for para in paragraphs:
            sentences = self._split_sentences(para)

            for sentence in sentences:
                words_in_sentence = len(sentence.split())

                if (current_size + words_in_sentence > self.max_chunk_size 
                        and current_chunk_sentences):
                    chunk_text = " ".join(current_chunk_sentences)

                    if len(chunk_text.split()) >= self.min_chunk_size:
                        chunk_id = hashlib.md5(
                            f"{source_id}_{chunk_index}_{self.strategy_name}".encode()
                        ).hexdigest()

                        chunks.append(Chunk(
                            id=chunk_id,
                            text=chunk_text,
                            source_id=source_id,
                            strategy=self.strategy_name,
                            metadata={
                                **metadata,
                                "chunk_index": chunk_index,
                                "sentence_count": len(current_chunk_sentences),
                                "boundary_type": "semantic_sentence"
                            },
                            token_count=current_size
                        ))
                        chunk_index += 1

                    current_chunk_sentences = [
                        current_chunk_sentences[-1], sentence
                    ] if current_chunk_sentences else [sentence]
                    current_size = sum(
                        len(s.split()) for s in current_chunk_sentences
                    )
                else:
                    current_chunk_sentences.append(sentence)
                    current_size += words_in_sentence

            if current_size > self.min_chunk_size:
                chunk_text = " ".join(current_chunk_sentences)
                chunk_id = hashlib.md5(
                    f"{source_id}_{chunk_index}_{self.strategy_name}".encode()
                ).hexdigest()

                chunks.append(Chunk(
                    id=chunk_id,
                    text=chunk_text,
                    source_id=source_id,
                    strategy=self.strategy_name,
                    metadata={
                        **metadata,
                        "chunk_index": chunk_index,
                        "sentence_count": len(current_chunk_sentences),
                        "boundary_type": "paragraph"
                    },
                    token_count=current_size
                ))
                chunk_index += 1
                current_chunk_sentences = []
                current_size = 0

        if current_chunk_sentences:
            chunk_text = " ".join(current_chunk_sentences)
            if len(chunk_text.split()) >= self.min_chunk_size:
                chunk_id = hashlib.md5(
                    f"{source_id}_{chunk_index}_{self.strategy_name}".encode()
                ).hexdigest()
                chunks.append(Chunk(
                    id=chunk_id,
                    text=chunk_text,
                    source_id=source_id,
                    strategy=self.strategy_name,
                    metadata={
                        **metadata,
                        "chunk_index": chunk_index,
                        "boundary_type": "end"
                    },
                    token_count=len(chunk_text.split())
                ))

        return chunks