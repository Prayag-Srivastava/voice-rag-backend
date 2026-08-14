import hashlib
from typing import List
from .base import Chunk
from .semantic import SemanticChunker
from .fixed_size import FixedSizeChunker

class HierarchicalChunker:
    def __init__(self):
        self.strategy_name = "hierarchical"
        self.parent_chunker = SemanticChunker(
            max_chunk_size=600, min_chunk_size=100
        )
        self.child_chunker = FixedSizeChunker(
            chunk_size=100, overlap=20
        )

    def chunk(
        self, 
        text: str, 
        source_id: str, 
        metadata: dict = {}
    ) -> List[Chunk]:
        all_chunks = []

        parent_chunks = self.parent_chunker.chunk(
            text, source_id, {**metadata, "level": "parent"}
        )

        for parent in parent_chunks:
            parent.strategy = f"{self.strategy_name}_parent"
            parent.metadata["is_parent"] = True
            all_chunks.append(parent)

            children = self.child_chunker.chunk(
                parent.text,
                parent.id,
                {
                    **metadata,
                    "level": "child",
                    "parent_id": parent.id,
                    "parent_source_id": source_id,
                    "is_child": True
                }
            )

            for child in children:
                child.strategy = f"{self.strategy_name}_child"
                child.id = hashlib.md5(
                    f"{parent.id}_{child.id}_child".encode()
                ).hexdigest()
                all_chunks.append(child)

        return all_chunks