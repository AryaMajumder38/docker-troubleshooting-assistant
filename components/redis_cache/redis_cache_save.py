import json
import uuid
import redis

from lfx.custom.custom_component.component import Component
from lfx.io import HandleInput, IntInput, MessageTextInput, Output, StrInput
from lfx.schema.message import Message


class RedisCacheSaveComponent(Component):
    display_name = "Redis Cache Save"
    description = (
        "Stores grounded Q&A pairs + query embeddings in Redis with a TTL for semantic caching, "
        "skipping out-of-scope refusals."
    )
    icon = "save"
    name = "RedisCacheSave"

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
            info="Original question from Redis Semantic Cache (Cache Miss).",
        ),
        MessageTextInput(
            name="answer",
            display_name="LLM Answer",
            info="Generated answer from Gemini.",
        ),
        HandleInput(
            name="embeddings",
            display_name="Embeddings",
            input_types=["Embeddings"],
            info="Same embedding model used for semantic cache lookup.",
        ),
        IntInput(
            name="ttl_seconds",
            display_name="Cache TTL (seconds)",
            value=3600,
            info="Time-to-live for cached answers in Redis (default 3600s = 1 hour).",
        ),
    ]

    outputs = [
        Output(display_name="Final Answer", name="final_answer", method="save_and_pass"),
    ]

    def save_and_pass(self) -> Message:
        query = (self.query or "").strip()
        answer = (self.answer or "").strip()

        # Do not cache out-of-scope refusals so adding new runbooks later works immediately
        if not query or not answer or "don't have a runbook covering this topic" in answer.lower():
            self.status = "Skipped caching (out-of-scope refusal or empty)"
            return Message(text=answer)

        try:
            vec = self.embeddings.embed_query(query)
            r = redis.from_url(self.redis_url, decode_responses=True, socket_connect_timeout=2)
            key = f"semcache:{uuid.uuid5(uuid.NAMESPACE_DNS, query.lower())}"
            payload = json.dumps({"question": query, "embedding": vec, "answer": answer})
            r.set(key, payload, ex=int(self.ttl_seconds))
            self.status = f"Cached in Redis ({key}, TTL={self.ttl_seconds}s)"
        except Exception as exc:
            self.status = f"Redis save skipped ({exc})"

        return Message(text=answer)
