from dataclasses import dataclass, field
from typing import Dict, Any

@dataclass
class Chunk:
    id: str
    text: str
    source_id: str
    strategy: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    char_start: int = 0
    char_end: int = 0
    token_count: int = 0