# DocAssist+ & VoiceBot — Production LangGraph Solution

Technlogies used **LangGraph**, **FastAPI**, **LangChain**, and **Pinecone**.

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                        FastAPI Gateway                          │
│         /documents/upload  │  /query  │  /chat  │  /health      │
└───────────────┬────────────┴────┬─────┴────┬────┴───────────────┘
                │                 │           │
     ┌──────────▼──────┐   ┌──────▼──────┐   ┌▼───────────────────┐
     │  Ingestion Graph │   │ Query Graph │  │  VoiceBot Graph    │
     │  (LangGraph)     │   │ (LangGraph) │  │  (LangGraph)       │
     └──────────┬───────┘   └──────┬──────┘  └─────────┬──────────┘
                │                  │                    │
     ┌──────────▼──────────────────▼────────────────────▼──────────┐
     │                     Shared Services                          │
     │  Pinecone (Vector)  │  Redis (Session)  │  OpenAI (LLM)     │
     └──────────────────────────────────────────────────────────────┘
```

---

## Project Structure

```
docassist/
├── app/
│   ├── api/
│   │   ├── routes_documents.py    # POST /documents/upload
│   │   ├── routes_query.py        # POST /query
│   │   └── routes_chat.py         # POST /chat (VoiceBot)
│   ├── core/
│   │   ├── config.py              # Settings (env vars)
│   │   └── dependencies.py        # FastAPI DI
│   ├── graph/
│   │   ├── ingestion_graph.py     # Document ingestion LangGraph
│   │   ├── query_graph.py         # RAG + intent/emotion LangGraph
│   │   └── voicebot_graph.py      # Multi-turn VoiceBot LangGraph
│   ├── models/
│   │   ├── schemas.py             # Pydantic request/response models
│   │   └── state.py               # LangGraph state definitions
│   ├── services/
│   │   ├── embeddings.py          # Embedding service
│   │   ├── vector_store.py        # Pinecone wrapper
│   │   ├── llm_service.py         # OpenAI/LLM wrapper
│   │   └── session_store.py       # Redis session management
│   └── utils/
│       ├── chunker.py             # Text chunking with overlap
│       ├── intent_detector.py     # Intent detection
│       └── emotion_detector.py    # Emotion detection
├── tests/
│   ├── test_ingestion.py
│   ├── test_query.py
│   └── test_voicebot.py
├── scripts/
│   └── seed_sample_data.py
├── docs/
│   └── architecture.md
├── docker-compose.yml
├── Dockerfile
├── requirements.txt
└── README.md
```

---

## Quick Start

### Prerequisites

- Python 3.11+
- Docker & Docker Compose
- OpenAI API Key

### 1. Clone & Install

```bash
git clone <repo>
cd docassist
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
# Edit .env and set OPENAI_API_KEY
```

### 3. Start Infrastructure

```bash
docker-compose up -d   # Starts Redis nad Fast API (Pinecone will be cloud-hosted)
```

### 4. Pre-requisite — Create Pinecone Index

- Sign up at https://pinecone.io
- Create a Serverless index with:
  - **Dimensions:** 1536
  - **Metric:** cosine
  - **Cloud:** aws / **Region:** us-east-1 (or your preferred region)
- Copy your API key into `.env`

### 5. API Docs

Open http://localhost:8000/docs

---

## Sample API Calls

### Upload Document

```bash
curl -X POST http://localhost:8000/documents/upload \
  -H "Content-Type: application/json" \
  -d '{
    "userId": "user_001",
    "documentId": "doc_001",
    "text": "Returns are accepted within 7 days of delivery. Refunds are processed within 5 business days."
  }'
```

### Query Document

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "userId": "user_001",
    "query": "This is ridiculous, my refund is still not processed"
  }'
```

### Multi-turn Chat (VoiceBot)

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{
    "sessionId": "sess_001",
    "userId": "user_001",
    "message": "Check my loan status"
  }'
```

---

## Tools & LLMs Used

| Component      | Technology                    |
| -------------- | ----------------------------- |
| Orchestration  | LangGraph 0.2.x               |
| LLM            | OpenAI GPT-4o-mini            |
| Embeddings     | OpenAI text-embedding-3-small |
| Vector Store   | Pinecone (Serverless)         |
| Session Memory | Redis                         |
| API Framework  | FastAPI                       |
| Deployment     | Docker + Docker Compose       |

---

## Assumptions

1. Single-tenant per `userId`; documents are isolated by Pinecone namespace (namespace=userId).
2. Pinecone index must be pre-created with dimension=1536 and metric=cosine.
3. Intent/emotion detection uses the LLM (zero-shot) with structured output.
4. Redis is used for session storage; in-memory fallback available for dev.
5. STT/TTS is mocked with a text interface (easily swappable with Whisper/ElevenLabs).
6. Top-K = 3 for retrieval; configurable via env.
