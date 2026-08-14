import os
from dotenv import load_dotenv

load_dotenv()

class Config:
    # API Keys
    SARVAM_API_KEY = os.getenv("SARVAM_API_KEY", "")
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
    
    # Vector Store
    CHROMA_PATH = "./chroma_db"
    COLLECTION_NAME = "msmarco_rag"
    
    # BM25
    BM25_INDEX_PATH = "./bm25_index.pkl"
    
    # Retrieval
    TOP_K = 5
    MIN_CONFIDENCE = 0.02
    MIN_GROUNDING_SCORE = 0.4
    
    # Chunking
    FIXED_CHUNK_SIZE = 256
    FIXED_OVERLAP = 32
    SEMANTIC_MAX_SIZE = 400
    SEMANTIC_MIN_SIZE = 50
    SLIDING_WINDOW_SIZE = 200
    SLIDING_STEP = 50
    HIERARCHICAL_PARENT_SIZE = 600
    HIERARCHICAL_CHILD_SIZE = 100
    
    # LLM
    GROQ_MODEL = "llama-3.1-8b-instant"
    MAX_TOKENS = 300
    TEMPERATURE = 0.1
    MAX_RETRIES = 2
    
    # Analytics
    LATENCY_WINDOW = 1000

config = Config()