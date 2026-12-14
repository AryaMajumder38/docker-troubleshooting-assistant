import os
import uuid
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from lfx.custom.custom_component.component import Component
from lfx.io import HandleInput, Output, StrInput
from lfx.schema.message import Message


class QdrantIngestComponent(Component):
    display_name = "Qdrant Ingest"
    description = "Embeds document chunks and upserts them into a Qdrant collection with source metadata."
    icon = "database"
    name = "QdrantIngest"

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
            info="Target Qdrant collection name.",
        ),
        HandleInput(
            name="chunks",
            display_name="Document Chunks",
            input_types=["Data", "DataFrame", "Table"],
            info="Output chunks from Split Text.",
        ),
        HandleInput(
            name="embeddings",
            display_name="Embeddings",
            input_types=["Embeddings"],
            info="Embedding model (e.g., Google Generative AI Embeddings).",
        ),
    ]

    outputs = [
        Output(display_name="Ingest Status", name="status_message", method="ingest_chunks"),
    ]

    def _extract_records(self, raw: Any) -> list[dict[str, str]]:
        records: list[dict[str, str]] = []
        if raw is None:
            return records

        # Handle Langflow DataFrame / Table (pandas-backed)
        if hasattr(raw, "to_dict"):
            rows = raw.to_dict(orient="records")
            for row in rows:
                text = str(row.get("text") or row.get("content") or "").strip()
                src = str(row.get("file_path") or row.get("source") or row.get("filename") or "unknown")
                if text:
                    records.append({"text": text, "source": os.path.basename(src)})
            return records

        # Handle Data or list[Data]
        items = raw if isinstance(raw, list) else [raw]
        for item in items:
            data_dict = item.data if hasattr(item, "data") and isinstance(item.data, dict) else {}
            text = str(getattr(item, "text", None) or data_dict.get("text") or "").strip()
            src = str(data_dict.get("file_path") or data_dict.get("source") or "unknown")
            if text:
                records.append({"text": text, "source": os.path.basename(src)})
        return records

    def ingest_chunks(self) -> Message:
        records = self._extract_records(self.chunks)
        if not records:
            msg = "No text chunks received to ingest."
            self.status = msg
            return Message(text=msg)

        texts = [r["text"] for r in records]
        vectors = self.embeddings.embed_documents(texts)
        vector_dim = len(vectors[0])

        client = QdrantClient(url=self.qdrant_url)
        existing = [c.name for c in client.get_collections().collections]

        # Recreate collection if dimension changed, otherwise keep existing
        if self.collection_name in existing:
            info = client.get_collection(self.collection_name)
            existing_size = info.config.params.vectors.size
            if existing_size != vector_dim:
                client.delete_collection(self.collection_name)
                existing.remove(self.collection_name)

        if self.collection_name not in existing:
            client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=vector_dim, distance=Distance.COSINE),
            )

        # Deterministic UUID5 prevents duplicate points if ingestion runs more than once
        points = [
            PointStruct(
                id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{rec['source']}::{rec['text']}")),
                vector=vec,
                payload={"text": rec["text"], "source": rec["source"]},
            )
            for rec, vec in zip(records, vectors, strict=True)
        ]

        client.upsert(collection_name=self.collection_name, points=points)
        sources = sorted({r["source"] for r in records})
        summary = (
            f"Upserted {len(points)} chunks (dim={vector_dim}) into Qdrant collection "
            f"'{self.collection_name}' from {len(sources)} file(s): {', '.join(sources)}"
        )
        self.status = summary
        return Message(text=summary)
