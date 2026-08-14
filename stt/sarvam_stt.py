import httpx
import time
import os
import tempfile

class SarvamSTT:
    def __init__(self, api_key: str):
        self.api_key = api_key
        self.base_url = "https://api.sarvam.ai/speech-to-text"

    async def transcribe(
        self,
        audio_bytes: bytes,
        language: str = "en-IN"
    ) -> dict:
        start = time.perf_counter()

        print(f"[STT] Audio size: {len(audio_bytes)} bytes")
        print(f"[STT] Language: {language}")
        print(f"[STT] API key present: {bool(self.api_key)}")
        print(f"[STT] API key length: {len(self.api_key) if self.api_key else 0}")

        if not self.api_key:
            return {
                "transcript": "",
                "error": "No Sarvam API key configured",
                "success": False,
                "latency_ms": 0
            }

        # Write to temp file
        with tempfile.NamedTemporaryFile(
            suffix=".wav", delete=False
        ) as tmp:
            tmp.write(audio_bytes)
            tmp_path = tmp.name

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                with open(tmp_path, 'rb') as f:
                    files = {
                        "file": ("audio.wav", f, "audio/wav")
                    }
                    data = {
                        "language_code": language,
                        "model": "saarika:v2.5"
                    }
                    headers = {
                        "api-subscription-key": self.api_key
                    }

                    print(f"[STT] Sending to Sarvam...")
                    response = await client.post(
                        self.base_url,
                        headers=headers,
                        files=files,
                        data=data
                    )

                    print(f"[STT] Response status: {response.status_code}")
                    print(f"[STT] Response body: {response.text[:500]}")

            if response.status_code != 200:
                return {
                    "transcript": "",
                    "error": f"Sarvam returned {response.status_code}: {response.text[:200]}",
                    "success": False,
                    "latency_ms": (time.perf_counter() - start) * 1000
                }

            data = response.json()
            latency_ms = (time.perf_counter() - start) * 1000

            transcript = data.get("transcript", "")
            print(f"[STT] Transcript: {transcript}")

            return {
                "transcript": transcript,
                "language_detected": language,
                "latency_ms": latency_ms,
                "success": True
            }

        except Exception as e:
            print(f"[STT] Exception: {type(e).__name__}: {str(e)}")
            return {
                "transcript": "",
                "error": f"{type(e).__name__}: {str(e)}",
                "success": False,
                "latency_ms": (time.perf_counter() - start) * 1000
            }
        finally:
            try:
                os.unlink(tmp_path)
            except Exception:
                pass