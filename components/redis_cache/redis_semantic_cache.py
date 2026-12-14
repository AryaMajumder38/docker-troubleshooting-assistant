import json
import numpy as np
import redis

from lfx.custom.custom_component.component import Component
from lfx.io import FloatInput, HandleInput, MessageTextInput, Output, StrInput
from lfx.schema.message import Message


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


class RedisSemanticCacheComponent(Component):
    display_name = "Redis Semantic Cache"
    description = (
        "Checks Redis for a semantically similar cached question using cosine similarity. "
        "Routes Cache HIT directly to output (0 LLM tokens) or forwards Cache MISS to RAG."
    )
    icon = "zap"
    name = "RedisSemanticCache"

    inputs = [
        StrInput(
            name="redis_url",
            display_name="Redis URL",
            value="redis://redis:6379/0",
            info="Redis connection URL (use redis://redis:6379/0 inside Docker Compose).",
        ),
        MessageTextInput(
            name="query",
            display_name="User Query",
            info="Connect Chat Input here.",
        ),
        HandleInput(
            name="embeddings",
            display_name="Embeddings",
            input_types=["Embeddings"],
            info="Same embedding model used to embed cached questions.",
        ),
        FloatInput(
            name="similarity_threshold",
            display_name="Cache Similarity Threshold",
            value=0.88,
            info="Minimum cosine similarity (0-1) to treat a rephrased question as a cache hit.",
        ),
    ]

    outputs = [
        Output(display_name="Cache Hit (Skip LLM)", name="cache_hit", method="on_cache_hit"),
        Output(display_name="Cache Miss (Run RAG)", name="cache_miss", method="on_cache_miss"),
    ]

    def _lookup(self) -> tuple[bool, str, float]:
        if hasattr(self, "_cached_decision"):
            return self._cached_decision

        query = (self.query or "").strip()
        if not query:
            self._cached_decision = (False, "", 0.0)
            return self._cached_decision

        try:
            r = redis.from_url(self.redis_url, decode_responses=True, socket_connect_timeout=2)
            keys = list(r.scan_iter(match="semcache:*", count=200))
            if not keys:
                self._cached_decision = (False, query, 0.0)
                return self._cached_decision

            q_vec = np.array(self.embeddings.embed_query(query), dtype=np.float32)
            best_score = 0.0
            best_answer = ""

            for key in keys:
                raw = r.get(key)
                if not raw:
                    continue
                entry = json.loads(raw)
                vec = np.array(entry.get("embedding", []), dtype=np.float32)
                if vec.shape != q_vec.shape:
                    continue
                score = _cosine_similarity(q_vec, vec)
                if score > best_score:
                    best_score = score
                    best_answer = entry.get("answer", "")

            if best_score >= float(self.similarity_threshold) and best_answer:
                tagged = (
                    f"⚡ **[Redis Semantic Cache Hit | similarity={best_score:.2f} | 0 LLM tokens]**\n\n"
                    f"{best_answer}"
                )
                self._cached_decision = (True, tagged, best_score)
            else:
                self._cached_decision = (False, query, best_score)
        except Exception as exc:
            # Fail open: if Redis is temporarily unavailable, continue to RAG
            self.status = f"Redis unavailable ({exc}); bypassing cache"
            self._cached_decision = (False, query, 0.0)

        return self._cached_decision

    def on_cache_hit(self) -> Message:
        is_hit, payload, score = self._lookup()
        if is_hit:
            self.stop("cache_miss")
            self.status = f"CACHE HIT (similarity={score:.2f}) — skipped LLM!"
            return Message(text=payload)
        self.stop("cache_hit")
        return Message(text="")

    def on_cache_miss(self) -> Message:
        is_hit, payload, score = self._lookup()
        if not is_hit:
            self.stop("cache_hit")
            self.status = f"CACHE MISS (best={score:.2f} < {self.similarity_threshold}) — routing to RAG"
            return Message(text=payload)
        self.stop("cache_miss")
        return Message(text="")
