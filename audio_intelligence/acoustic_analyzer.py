import numpy as np
import time
from typing import Dict, Any
import io

class AcousticAnalyzer:
    """
    Analyzes audio signal to extract speaking patterns.
    
    This modifies HOW we retrieve — not just WHAT we retrieve.
    Nobody else will have this.
    """

    def analyze(self, audio_bytes: bytes) -> Dict[str, Any]:
        """
        Analyze audio and return retrieval modifiers
        """
        start = time.perf_counter()

        try:
            import librosa
            import soundfile as sf

            # Load audio from bytes
            audio_buffer = io.BytesIO(audio_bytes)
            audio_array, sample_rate = sf.read(audio_buffer)

            # Convert to mono if stereo
            if len(audio_array.shape) > 1:
                audio_array = audio_array.mean(axis=1)

            audio_array = audio_array.astype(np.float32)

            analysis = self._full_analysis(audio_array, sample_rate)
            analysis["analysis_latency_ms"] = (
                time.perf_counter() - start
            ) * 1000
            analysis["success"] = True

            return analysis

        except Exception as e:
            return {
                "success": False,
                "error": str(e),
                "retrieval_modifiers": self._default_modifiers(),
                "speaking_style": "unknown"
            }

    def _full_analysis(
        self, 
        audio: np.ndarray, 
        sr: int
    ) -> Dict[str, Any]:
        import librosa

        # ── 1. Speaking Pace ──────────────────────────────────
        # Count zero crossings as proxy for speech rate
        zero_crossings = librosa.zero_crossings(audio, pad=False)
        zcr = float(np.mean(zero_crossings))
        
        # Normalize to pace score
        if zcr < 0.05:
            pace = "slow"
            pace_score = 0.2
        elif zcr < 0.1:
            pace = "normal"
            pace_score = 0.5
        else:
            pace = "fast"
            pace_score = 0.9

        # ── 2. Energy / Confidence ────────────────────────────
        rms = float(np.sqrt(np.mean(audio ** 2)))
        
        if rms < 0.01:
            energy = "low"
            confidence_score = 0.2
        elif rms < 0.05:
            energy = "medium"
            confidence_score = 0.5
        else:
            energy = "high"
            confidence_score = 0.9

        # ── 3. Hesitation Detection ───────────────────────────
        # Detect silent gaps (hesitations like "umm", "ahh")
        frame_length = int(sr * 0.025)  # 25ms frames
        hop_length = int(sr * 0.010)    # 10ms hop
        
        rms_frames = librosa.feature.rms(
            y=audio, 
            frame_length=frame_length,
            hop_length=hop_length
        )[0]
        
        silence_threshold = float(np.mean(rms_frames)) * 0.3
        silent_frames = np.sum(rms_frames < silence_threshold)
        total_frames = len(rms_frames)
        silence_ratio = silent_frames / max(total_frames, 1)
        
        if silence_ratio > 0.4:
            hesitation_level = "high"
            is_hesitant = True
        elif silence_ratio > 0.2:
            hesitation_level = "medium"
            is_hesitant = False
        else:
            hesitation_level = "low"
            is_hesitant = False

        # ── 4. Pitch / Tone Analysis ──────────────────────────
        pitches, magnitudes = librosa.piptrack(y=audio, sr=sr)
        
        pitch_values = []
        for t in range(pitches.shape[1]):
            index = magnitudes[:, t].argmax()
            pitch = pitches[index, t]
            if pitch > 0:
                pitch_values.append(pitch)

        if pitch_values:
            mean_pitch = float(np.mean(pitch_values))
            pitch_variation = float(np.std(pitch_values))
        else:
            mean_pitch = 150.0
            pitch_variation = 20.0

        # Higher pitch variation = more expressive/emotional
        if pitch_variation > 50:
            tone = "expressive"
        elif pitch_variation > 20:
            tone = "normal"
        else:
            tone = "monotone"

        # ── 5. Query Type Inference ───────────────────────────
        # Rising pitch at end = question
        # Falling pitch at end = statement
        if len(pitch_values) > 10:
            end_pitches = pitch_values[-len(pitch_values)//4:]
            start_pitches = pitch_values[:len(pitch_values)//4]
            
            pitch_trend = (
                float(np.mean(end_pitches)) - float(np.mean(start_pitches))
            )
            is_question_tone = pitch_trend > 10
        else:
            is_question_tone = True  # default assume question

        # ── 6. Build Retrieval Modifiers ──────────────────────
        modifiers = self._build_retrieval_modifiers(
            pace=pace,
            pace_score=pace_score,
            confidence_score=confidence_score,
            is_hesitant=is_hesitant,
            hesitation_level=hesitation_level,
            tone=tone,
            is_question_tone=is_question_tone
        )

        # ── 7. Determine Speaking Style ───────────────────────
        if confidence_score > 0.7 and pace_score > 0.6:
            speaking_style = "confident_expert"
        elif is_hesitant or confidence_score < 0.3:
            speaking_style = "uncertain_novice"
        elif pace_score < 0.3:
            speaking_style = "careful_methodical"
        else:
            speaking_style = "normal"

        return {
            "acoustic_features": {
                "pace": pace,
                "pace_score": pace_score,
                "energy": energy,
                "confidence_score": confidence_score,
                "hesitation_level": hesitation_level,
                "is_hesitant": is_hesitant,
                "silence_ratio": float(silence_ratio),
                "tone": tone,
                "mean_pitch_hz": round(mean_pitch, 2),
                "pitch_variation": round(pitch_variation, 2),
                "is_question_tone": is_question_tone
            },
            "speaking_style": speaking_style,
            "retrieval_modifiers": modifiers
        }

    def _build_retrieval_modifiers(
        self,
        pace: str,
        pace_score: float,
        confidence_score: float,
        is_hesitant: bool,
        hesitation_level: str,
        tone: str,
        is_question_tone: bool
    ) -> Dict[str, Any]:
        """
        Convert acoustic features into retrieval parameter changes
        This is what makes the retrieval adapt to HOW you speak
        """
        modifiers = {
            # How many chunks to retrieve
            "top_k_multiplier": 1.0,
            
            # Prefer simpler or more complex chunks
            "prefer_content_type": "any",
            
            # Boost BM25 (exact match) or vector (semantic)
            "vector_weight": 0.7,
            "bm25_weight": 0.3,
            
            # Min confidence threshold adjustment
            "confidence_threshold_adjustment": 0.0,
            
            # Prefer shorter or longer chunks
            "prefer_chunk_length": "any",
            
            # Answer style hint for LLM
            "answer_style": "balanced",
            
            # Reasoning
            "reasoning": []
        }

        reasons = []

        # Hesitant speaker → get more context, simpler explanations
        if is_hesitant:
            modifiers["top_k_multiplier"] = 1.5
            modifiers["prefer_content_type"] = "definition"
            modifiers["answer_style"] = "simple_detailed"
            modifiers["confidence_threshold_adjustment"] = -0.05
            reasons.append(
                "Hesitation detected → retrieving more context, "
                "preferring explanatory chunks"
            )

        # Fast confident speaker → precise, factual answer
        if pace == "fast" and confidence_score > 0.6:
            modifiers["top_k_multiplier"] = 0.8
            modifiers["prefer_content_type"] = "factual"
            modifiers["answer_style"] = "concise_precise"
            modifiers["bm25_weight"] = 0.5
            modifiers["vector_weight"] = 0.5
            reasons.append(
                "Confident fast speech → retrieving fewer, "
                "more precise factual chunks"
            )

        # Slow careful speaker → thorough answer
        if pace == "slow" and not is_hesitant:
            modifiers["answer_style"] = "thorough"
            modifiers["prefer_chunk_length"] = "long"
            reasons.append(
                "Slow careful speech → providing thorough answer"
            )

        # Rising pitch = question → semantic search more important
        if is_question_tone:
            modifiers["vector_weight"] = min(
                0.85, modifiers["vector_weight"] + 0.1
            )
            reasons.append(
                "Question intonation detected → boosting semantic search"
            )

        modifiers["reasoning"] = reasons
        return modifiers

    def _default_modifiers(self) -> Dict[str, Any]:
        return {
            "top_k_multiplier": 1.0,
            "prefer_content_type": "any",
            "vector_weight": 0.7,
            "bm25_weight": 0.3,
            "confidence_threshold_adjustment": 0.0,
            "prefer_chunk_length": "any",
            "answer_style": "balanced",
            "reasoning": []
        }