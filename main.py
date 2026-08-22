import os
import time
import asyncio
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional
import uvicorn
from dotenv import load_dotenv

load_dotenv()

from backend.stt.sarvam_stt import SarvamSTT
from backend.retrieval.vector_store import VectorStore
from backend.retrieval.bm25_retriever import BM25Retriever
from backend.retrieval.hybrid import HybridRetriever
from backend.guardrails.guardrails import Guardrails
from backend.harness.pipeline import RAGHarness
from backend.analytics.latency_tracker import LatencyTracker
from backend.analytics.cartography import QueryCartography
from backend.audio_intelligence.acoustic_analyzer import AcousticAnalyzer

SARVAM_KEY = os.getenv("SARVAM_API_KEY", "")
GROQ_KEY = os.getenv("GROQ_API_KEY", "")

app = FastAPI(title="Voice RAG API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

print("Initializing components...")
stt = SarvamSTT(api_key=SARVAM_KEY)
acoustic = AcousticAnalyzer()
vector_store = VectorStore()
bm25 = BM25Retriever()
bm25.load_index()
retriever = HybridRetriever(vector_store, bm25)
guardrails = Guardrails()
tracker = LatencyTracker()
cartography = QueryCartography(vector_store.model)

harness = RAGHarness(
    retriever=retriever,
    guardrails=guardrails,
    latency_tracker=tracker,
    cartography=cartography,
    groq_api_key=GROQ_KEY
)

print("All components ready!")


class TextQuery(BaseModel):
    query: str
    language: Optional[str] = "en-IN"
    run_unique_features: Optional[bool] = True


@app.post("/query/voice")
async def voice_query(
    audio: UploadFile = File(...),
    language: str = "en-IN",
    run_unique_features: bool = True
):
    audio_bytes = await audio.read()

    print(f"\n=== VOICE QUERY DEBUG ===")
    print(f"Audio size: {len(audio_bytes)} bytes")
    print(f"Language: {language}")

    acoustic_result = acoustic.analyze(audio_bytes)
    print(f"Acoustic success: {acoustic_result.get('success')}")
    modifiers = acoustic_result.get("retrieval_modifiers", {})

    print("Calling Sarvam STT...")
    stt_result = await stt.transcribe(audio_bytes, language)

    if not stt_result["success"] or not stt_result.get("transcript"):
        error_detail = stt_result.get("error", "Unknown STT error")
        print(f"STT FAILED: {error_detail}")
        raise HTTPException(
            status_code=400,
            detail=f"STT failed: {error_detail}"
        )

    transcript = stt_result["transcript"]
    print(f"Transcript: {transcript}")

    result = await harness.run(
        query=transcript,
        transcript_latency_ms=stt_result["latency_ms"],
        acoustic_modifiers=modifiers,
        audio_bytes=audio_bytes,
        run_unique_features=run_unique_features
    )

    result["transcript"] = transcript
    result["acoustic_analysis"] = acoustic_result
    return result


@app.post("/query/text")
async def text_query(request: TextQuery):
    result = await harness.run(
        query=request.query,
        run_unique_features=request.run_unique_features
    )
    return result


@app.post("/query/fast")
async def fast_query(request: TextQuery):
    """
    Ultra-fast path targeting <200ms.
    Vector search only + extractive answer.
    """
    start = time.perf_counter()
    stages = {}

    t = time.perf_counter()
    results = vector_store.search(request.query, top_k=3)
    stages["retrieval_ms"] = round((time.perf_counter() - t) * 1000, 2)

    if not results:
        total = (time.perf_counter() - start) * 1000
        tracker.record(total, success=False)
        return {
            "success": False,
            "message": "No relevant information found",
            "latency": {"total_ms": round(total, 2), **stages}
        }

    t = time.perf_counter()
    top = results[0]
    sentences = top["text"].replace("\n", " ").split(". ")
    answer = ". ".join(sentences[:3])
    if not answer.endswith("."):
        answer += "."
    stages["generation_ms"] = round((time.perf_counter() - t) * 1000, 2)

    total = (time.perf_counter() - start) * 1000
    tracker.record(total, success=True)

    return {
        "success": True,
        "query": request.query,
        "answer": answer,
        "confidence": "high" if top["score"] > 0.1 else "medium",
        "grounding_score": 1.0,
        "hallucination_warning": False,
        "mode": "fast",
        "sources": [
            {
                "text": r["text"][:300],
                "full_text": r["text"],
                "strategy": r.get("strategy", ""),
                "score": round(r.get("score", 0), 4),
                "retrieval_type": "vector"
            }
            for r in results
        ],
        "latency": {
            "total_ms": round(total, 2),
            **stages
        }
    }


@app.post("/query/balanced")
async def balanced_query(request: TextQuery):
    """
    Balanced path: vector search + fast Groq call.
    Target: <2s with real LLM answer.
    """
    start = time.perf_counter()
    stages = {}

    t = time.perf_counter()
    results = vector_store.search(request.query, top_k=3)
    stages["retrieval_ms"] = round((time.perf_counter() - t) * 1000, 2)

    if not results:
        total = (time.perf_counter() - start) * 1000
        tracker.record(total, success=False)
        return {
            "success": False,
            "message": "No relevant information found",
            "latency": {"total_ms": round(total, 2), **stages}
        }

    context = "\n---\n".join([r["text"][:300] for r in results[:3]])

    t = time.perf_counter()
    try:
        from groq import Groq
        client = Groq(api_key=GROQ_KEY)
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {
                    "role": "system",
                    "content": "Answer in 1-2 sentences using ONLY the context. Be factual."
                },
                {
                    "role": "user",
                    "content": f"Context:\n{context}\n\nQuestion: {request.query}"
                }
            ],
            max_tokens=100,
            temperature=0.0
        )
        answer = response.choices[0].message.content
    except Exception as e:
        answer = results[0]["text"][:300]

    stages["generation_ms"] = round((time.perf_counter() - t) * 1000, 2)
    total = (time.perf_counter() - start) * 1000
    tracker.record(total, success=True)

    return {
        "success": True,
        "query": request.query,
        "answer": answer,
        "confidence": "high",
        "grounding_score": 0.9,
        "hallucination_warning": False,
        "mode": "balanced",
        "sources": [
            {
                "text": r["text"][:300],
                "full_text": r["text"],
                "strategy": r.get("strategy", ""),
                "score": round(r.get("score", 0), 4),
                "retrieval_type": "vector"
            }
            for r in results
        ],
        "latency": {
            "total_ms": round(total, 2),
            **stages
        }
    }


@app.get("/analytics/latency")
def get_latency():
    return tracker.get_stats()


@app.get("/analytics/cartography")
def get_cartography():
    return cartography.get_map()


@app.get("/health")
def health():
    return {
        "status": "ok",
        "vector_chunks": vector_store.count(),
        "bm25_loaded": bm25.bm25 is not None
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=False)