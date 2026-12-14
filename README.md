# Docker Troubleshooting Assistant (Langflow + Qdrant + Redis + Gemini)

A containerized, RAG-powered **Docker Troubleshooting Assistant** built in **Langflow** that diagnoses common Docker & Docker Compose production issues using structured runbooks, **Hybrid Search (Qdrant Dense Vector + BM25 via Reciprocal Rank Fusion)**, and a **Redis Semantic Cache** that short-circuits rephrased repeat queries with zero LLM token cost.

> Built as a technical submission for the **IMESH AI Engineering Intern** assignment — designed to stay clean and readable while demonstrating real backend & AI infrastructure engineering practices (reproducible Docker Compose setup, hybrid retrieval, semantic caching, strict hallucination guardrails, and automated evaluation).

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["Ingestion Pipeline (Run Once)"]
        A["Directory\n(/app/knowledge/*.txt)"] --> B["Split Text\n(Section-Aware Chunks)"]
        B --> C["Qdrant Ingest\n(Deterministic UUID5 Upsert)"]
        E["Google Generative AI\nEmbeddings\n(gemini-embedding-001)"] --> C
    end

    subgraph Query["Query Pipeline (Per User Message)"]
        U["Chat Input"] --> RC{"Redis Semantic Cache\n(Cosine >= 0.88)"}
        E --> RC
        RC -- "Cache HIT (~0.8s, 0 LLM tokens)" --> HIT["Chat Output\n(Cache Hit)"]
        RC -- "Cache MISS" --> QS["Qdrant Hybrid Search\n(Dense + BM25 RRF,\nmin_score >= 0.45)"]
        E --> QS
        QS --> PT["Prompt Template\n(Grounded + Citations\n+ Abstention Rules)"]
        RC -- "Cache MISS" --> PT
        PT --> LLM["Google Generative AI\n(gemini-3.5-flash-lite,\ntemp=0.1)"]
        LLM --> RS["Redis Cache Save\n(TTL=3600s, Skips Refusals)"]
        E --> RS
        RS --> OUT["Chat Output\n(RAG)"]
    end
```

### Langflow Workflow Canvas
![Langflow Workflow Canvas](docs/screenshots/01_langflow_workflow.png)

---

## Technology Used

| Component | Technology | Role |
|---|---|---|
| **Workflow Engine** | **Langflow 1.14** (`langflowai/langflow:latest`) | Visual workflow orchestration, Playground UI, REST API |
| **LLM** | **Google Gemini** (`gemini-3.5-flash-lite`, `temp=0.1`) | Grounded troubleshooting generation |
| **Embedding Model** | **Google Gemini Embeddings** (`models/gemini-embedding-001`, 3072-dim) | Shared dense embeddings for runbooks, queries, and semantic cache |
| **Vector Database** | **Qdrant** (`qdrant/qdrant:latest`) | Stores embedded runbook chunks + `source` filename metadata |
| **Semantic Cache** | **Redis 7** (`redis:7-alpine`, AOF enabled) | Caches grounded Q&A pairs + query vectors with 1-hour TTL |
| **Infrastructure** | **Docker Compose** | 1-command local startup over a dedicated `rag_net` bridge network |

---

## Repository Structure

```text
docker-troubleshooting-assistant/
├── docker-compose.yml              # Langflow + Qdrant + Redis on shared bridge network
├── .env.example                    # Template for GOOGLE_API_KEY (never commit .env)
├── langflow/
│   └── workflow.json               # Exported Langflow workflow (0 hardcoded secrets)
├── knowledge/                      # 4 structured Docker troubleshooting runbooks
│   ├── 01_container_crashes_and_exit_codes.txt
│   ├── 02_docker_networking_and_dns.txt
│   ├── 03_ports_volumes_and_permissions.txt
│   └── 04_image_builds_and_compose_debugging.txt
├── components/                     # Custom Python Langflow components
│   ├── qdrant/
│   │   ├── qdrant_ingest.py        # Idempotent UUID5 chunk upserts into Qdrant
│   │   └── qdrant_search.py        # Hybrid Dense + BM25 RRF retrieval + min_score gate
│   └── redis_cache/
│       ├── redis_semantic_cache.py # Fail-open semantic cache lookup & conditional router
│       └── redis_cache_save.py     # TTL cache writer (skips out-of-scope refusals)
├── eval/
│   └── test_flow.py                # 7-case automated evaluation suite (stdlib only)
└── docs/
    └── screenshots/                # Real workflow & Playground test screenshots
```

---

## Key Engineering Decisions

1. **Hybrid Retrieval (Dense Vector + BM25 via RRF):** DevOps queries contain exact error codes and CLI flags (`Exit Code 137`, `OOMKilled`, `127.0.0.11`, `docker compose down -v`). Combining Qdrant cosine search with BM25 lexical scoring via Reciprocal Rank Fusion (`1 / (60 + rank)`) improves precision over pure embeddings alone.
2. **Redis Semantic Cache with Conditional Routing:** Exact string caching misses rephrased questions. Embedding incoming queries and checking Redis entries at `cosine >= 0.88` routes semantically equivalent repeat questions straight to `Chat Output (Cache Hit)` via Langflow's native `self.stop("cache_miss")` — cutting response latency from **~4.6s down to ~0.8s** with **zero Gemini LLM tokens burned**.
   - **Fail-open design:** If Redis is unreachable, lookup falls through cleanly to Qdrant + Gemini instead of crashing.
   - **No negative caching:** Out-of-scope refusals are intentionally *not* saved to Redis so newly added runbooks work immediately without waiting for TTL expiry.
3. **Two-Layer Hallucination Guardrail:** `Qdrant Hybrid Search` enforces `min_score = 0.45` (returning `NO_RELEVANT_CONTEXT_FOUND` when nothing matches), and `Prompt Template` strictly forbids answering from pretraining memory and requires citing the exact runbook filename.
4. **Zero-Secret Portability:** Both Gemini components bind to Langflow's `GOOGLE_API_KEY` Global Variable (`load_from_db: true`) populated from `.env` at runtime — no keys exist anywhere in `langflow/workflow.json`.

---

## How to Run

### Prerequisites
- Docker & Docker Compose
- A Google Gemini API key ([Google AI Studio](https://aistudio.google.com/apikey))

### Steps
1. **Configure your API key:**
   ```bash
   cp .env.example .env
   # Edit .env and set GOOGLE_API_KEY=<your_key>
   ```
2. **Start Langflow, Qdrant, and Redis:**
   ```bash
   docker compose up -d
   ```
   - Langflow UI: `http://localhost:7860` (auto-login enabled for local dev)
   - Qdrant Dashboard: `http://localhost:6333/dashboard`
3. **Import & Run the Workflow:**
   - In Langflow, click **Upload a Flow** (or drag-and-drop) and select `langflow/workflow.json`.
   - Click the **▶ (Play)** icon on **`Qdrant Ingest`** once to embed and index all 4 runbooks from `/app/knowledge` into Qdrant (`14` section chunks, `3072`-dim vectors).
   - Open **▶ Playground** and start asking Docker troubleshooting questions!
4. **(Optional) Run the Automated Evaluation Suite:**
   ```bash
   python3 eval/test_flow.py
   ```

---

## Example Questions Tested & Real Screenshots

### 1. Grounded Troubleshooting Answer (Cold Query — Hybrid RAG + Source Citation)
> **Prompt:** *"My Docker container keeps crashing with Exit Code 137. How do I diagnose and fix it?"*

![Grounded RAG Answer](docs/screenshots/02_rag_grounded_answer.png)

### 2. Rephrased Repeat Question (Redis Semantic Cache Hit — 0 LLM Tokens!)
> **Prompt:** *"Why did Docker kill my container with code 137 and how do I fix it?"*
> Routed directly through `Chat Output (Cache Hit)` at `similarity=0.95` — notice zero token consumption and a ~3–5× latency drop.

![Redis Semantic Cache Hit](docs/screenshots/03_redis_semantic_cache_hit.png)

### 3. Out-of-Scope Hallucination Traps (Clean Grounded Refusal)
> **Prompts:** *"How do I configure AWS Lambda with API Gateway?"* and *"Write a Python script to scrape live stock prices from Yahoo Finance."*
> Both return clean refusals with zero hallucination and are skipped by `Redis Cache Save`.

![Out-of-Scope Refusal](docs/screenshots/04_out_of_scope_refusal.png)

---

## Automated Evaluation Results (`eval/test_flow.py`)

Executed end-to-end against Langflow's REST API (`POST /api/v1/run/{flow_id}`):

| Test Case | Route | Latency | Status |
|---|---|---:|---|
| Runbook 01 — OOMKilled Exit Code 137 (Cold) | `RAG` | 12.61s | **PASS** |
| Semantic Cache Hit — Rephrased Exit Code 137 | `CACHE_HIT` | **0.88s** | **PASS** |
| Runbook 02 — Container `localhost` Connection Refused | `RAG` | 3.87s | **PASS** |
| Runbook 03 — Data Lost After `docker compose down -v` | `RAG` | 10.23s | **PASS** |
| Runbook 04 — `depends_on` Startup Race Condition | `RAG` | 2.89s | **PASS** |
| Hallucination Trap 1 — AWS Lambda (Out-of-Scope) | `RAG` | 9.27s | **PASS** |
| Hallucination Trap 2 — Stock Scraper (Out-of-Scope) | `RAG` | 9.64s | **PASS** |
| **Total** | — | — | **7 / 7 PASS** |

---

## Real Engineering Issues Hit & Fixed While Building

1. **Chunking Boundary Bug Caught by Automated Eval:** With `chunk_size=750` and `\n\n` splitting, our eval script failed on Case 1 (`6/7`) — inspecting the Qdrant payloads revealed that Section 3 (`Exit Code 137`) had been sliced into 3 fragments, leaving the `Diagnostic Commands` chunk (`docker inspect`) without the string `"137"`. Switching `Split Text` to section-aware boundaries (`14` cohesive chunks instead of `32` fragments) brought eval accuracy straight to **7/7**.
2. **Non-Root Container Volume Permission Error (`EACCES`):** Mounting a custom `/app/langflow_data` path failed with `PermissionError` because `langflowai/langflow` runs as `uid=1000(user)`. Inspecting `/app` inside the image and mounting the pre-owned `/app/langflow` directory fixed it cleanly.
3. **Ephemeral SQLite State Loss on Container Recreate:** By default, Langflow created `langflow.db` inside `.venv/lib/python3.14/site-packages/langflow/`, wiping flows on `docker compose up`. Pinning `LANGFLOW_DATABASE_URL=sqlite:////app/langflow/langflow.db` persisted flows inside the named Docker volume.
4. **Local File Access Sandbox:** Langflow 1.14 defaults to `LANGFLOW_RESTRICT_LOCAL_FILE_ACCESS=true`; enabling `false` while mounting `./knowledge:/app/knowledge:ro` (read-only) kept ingestion safe and reproducible.

---

## Future Improvements

- **Multi-Turn Conversation Memory:** Add Langflow `Message History` (backed by Redis/Postgres) so engineers can ask follow-up questions like *"Show me the exact YAML for step 2"* without repeating context.
- **Read-Only Diagnostic Tool Calling (Agent Mode):** Give an agent read-only tools (e.g., inspecting container exit codes or parsing pasted `docker compose` / `kubectl describe` output) before retrieving matching runbooks — closer to full agentic operations.
- **Cross-Encoder Reranking & Streaming:** Add a lightweight cross-encoder reranker if the knowledge base grows beyond hundreds of runbooks, and enable token streaming for lower time-to-first-token.
