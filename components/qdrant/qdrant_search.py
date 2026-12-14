import math
import re
from collections import Counter

from qdrant_client import QdrantClient

from lfx.custom.custom_component.component import Component
from lfx.io import FloatInput, HandleInput, IntInput, MessageTextInput, Output, StrInput
from lfx.schema.message import Message

_TOKEN_RE = re.compile(r"[a-z0-9_./:-]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def _bm25_scores(query: str, docs: list[str], k1: float = 1.5, b: float = 0.75) -> list[float]:
    """Lightweight BM25 scorer for exact error codes, CLI flags, and exit codes."""
    q_tokens = _tokenize(query)
    if not q_tokens or not docs:
        return [0.0] * len(docs)

    tokenized_docs = [_tokenize(d) for d in docs]
    n_docs = len(tokenized_docs)
    avgdl = sum(len(d) for d in tokenized_docs) / max(n_docs, 1)

    df: Counter[str] = Counter()
    for d in tokenized_docs:
        for tok in set(d):
            df[tok] += 1

    scores: list[float] = []
    for d in tokenized_docs:
        tf = Counter(d)
        dl = len(d)
        score = 0.0
        for tok in q_tokens:
            if tok not in tf:
                continue
            idf = math.log(1.0 + (n_docs - df[tok] + 0.5) / (df[tok] + 0.5))
            denom = tf[tok] + k1 * (1.0 - b + b * (dl / max(avgdl, 1.0)))
            score += idf * (tf[tok] * (k1 + 1.0)) / max(denom, 1e-9)
        scores.append(score)
    return scores


class QdrantSearchComponent(Component):
    display_name = "Qdrant Hybrid Search"
    description = (
        "Hybrid retrieval combining Qdrant dense vector search + BM25 keyword scoring via "
        "Reciprocal Rank Fusion (RRF), gated by a cosine similarity threshold."
    )
    icon = "search"
    name = "QdrantSearch"

    inputs = [
        StrInput(
            name="qdrant_url",
            display_name="Qdrant URL",
            value="http://qdrant:6333",
            info="URL of the Qdrant server (use http://qdrant:6333 inside Docker Compose).",
        ),
        StrInput(
            name="collection_name",
            display_name="Collection Name",
            value="docker_troubleshooting",
            info="Qdrant collection to search.",
        ),
        MessageTextInput(
            name="search_query",
            display_name="Search Query",
            info="User troubleshooting query.",
        ),
        HandleInput(
            name="embeddings",
            display_name="Embeddings",
            input_types=["Embeddings"],
            info="Same embedding model used during ingestion.",
        ),
        IntInput(
            name="top_k",
            display_name="Top K Results",
            value=4,
            info="Final number of fused chunks to return.",
        ),
        FloatInput(
            name="min_score",
            display_name="Min Similarity Score",
            value=0.45,
            info="Dense cosine similarity gate to block out-of-scope hallucinations.",
        ),
        IntInput(
            name="rrf_k",
            display_name="RRF Constant (k)",
            value=60,
            advanced=True,
            info="Smoothing constant k in Reciprocal Rank Fusion: 1 / (k + rank).",
        ),
    ]

    outputs = [
        Output(display_name="Retrieved Context", name="context_message", method="search_qdrant"),
    ]

    def search_qdrant(self) -> Message:
        query = (self.search_query or "").strip()
        if not query:
            self.status = "Empty query"
            return Message(text="NO_RELEVANT_CONTEXT_FOUND")

        query_vector = self.embeddings.embed_query(query)
        client = QdrantClient(url=self.qdrant_url)

        # Stage 1: Dense vector search gated by min_score (blocks out-of-scope queries)
        dense_res = client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            limit=max(self.top_k * 3, 12),
            score_threshold=self.min_score,
            with_payload=True,
        )
        dense_hits = dense_res.points or []
        if not dense_hits:
            self.status = f"0 chunks passed min_score={self.min_score}"
            return Message(text="NO_RELEVANT_CONTEXT_FOUND")

        # Stage 2: BM25 lexical scoring over candidate chunks (excels at exit codes & CLI flags)
        candidates = []
        for rank, hit in enumerate(dense_hits, start=1):
            payload = hit.payload or {}
            candidates.append(
                {
                    "id": str(hit.id),
                    "source": payload.get("source", "unknown"),
                    "text": payload.get("text", ""),
                    "dense_score": float(hit.score),
                    "dense_rank": rank,
                }
            )

        bm25_vals = _bm25_scores(query, [c["text"] for c in candidates])
        for c, b_val in zip(candidates, bm25_vals, strict=True):
            c["bm25_score"] = b_val

        bm25_order = sorted(range(len(candidates)), key=lambda i: candidates[i]["bm25_score"], reverse=True)
        for rank, idx in enumerate(bm25_order, start=1):
            candidates[idx]["bm25_rank"] = rank

        # Stage 3: Reciprocal Rank Fusion (RRF)
        k = max(int(self.rrf_k), 1)
        for c in candidates:
            c["rrf_score"] = (1.0 / (k + c["dense_rank"])) + (1.0 / (k + c["bm25_rank"]))

        fused = sorted(candidates, key=lambda c: c["rrf_score"], reverse=True)[: self.top_k]

        blocks = [
            f"[{idx}] Source: {c['source']} (dense={c['dense_score']:.2f}, bm25={c['bm25_score']:.2f}, rrf={c['rrf_score']:.4f})\n{c['text']}"
            for idx, c in enumerate(fused, start=1)
        ]
        self.status = f"Hybrid RRF retrieved {len(fused)} chunks (top dense={fused[0]['dense_score']:.2f}, bm25={fused[0]['bm25_score']:.2f})"
        return Message(text="\n\n---\n\n".join(blocks))
