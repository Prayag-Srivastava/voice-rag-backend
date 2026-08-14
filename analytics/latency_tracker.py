import time
import statistics
from collections import deque
from typing import List, Dict, Optional

class LatencyTracker:
    def __init__(self, window_size: int = 1000):
        self.latencies = deque(maxlen=window_size)
        self.records = []

    def record(
        self,
        latency_ms: float,
        success: bool = True,
        metadata: dict = {}
    ):
        entry = {
            "latency_ms": latency_ms,
            "success": success,
            "timestamp": time.time(),
            **metadata
        }
        self.latencies.append(latency_ms)
        self.records.append(entry)

    def get_percentiles(self) -> Dict:
        data = sorted(list(self.latencies))

        if not data:
            return {
                "p50": 0, "p70": 0, "p90": 0,
                "p95": 0, "p100": 0, "count": 0,
                "mean": 0, "min": 0
            }

        n = len(data)

        def p(pct):
            idx = int(pct / 100 * n)
            return round(data[min(idx, n - 1)], 2)

        return {
            "p50": p(50),
            "p70": p(70),
            "p90": p(90),
            "p95": p(95),
            "p100": round(data[-1], 2),
            "count": n,
            "mean": round(statistics.mean(data), 2),
            "min": round(data[0], 2)
        }

    def get_stats(self) -> Dict:
        success_lat = [
            r["latency_ms"] for r in self.records if r["success"]
        ]
        return {
            "overall": self.get_percentiles(),
            "total_requests": len(self.records),
            "success_count": len(success_lat),
            "success_rate": round(
                len(success_lat) / max(len(self.records), 1) * 100, 1
            )
        }