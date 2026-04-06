# Architecture & Design Decisions

## Section A — System Design

### End-to-End Architecture

```
┌──────────────────────────────────────────────────────────────────────────┐
│                           CLIENT (HTTP/REST)                              │
└──────────┬───────────────────────┬───────────────────────────────────────┘
           │                       │
  POST /documents/upload    POST /query          POST /chat
           │                       │                   │
┌──────────▼───────────────────────▼───────────────────▼──────────────────┐
│                        FastAPI Gateway                                    │
│                  (auth middleware, rate limiting, logging)                │
└──────────┬───────────────────────┬───────────────────┬──────────────────┘
           │                       │                   │
  ┌────────▼────────┐   ┌──────────▼──────┐   ┌───────▼────────────────┐
  │ Ingestion Graph │   │  Query Graph    │   │   VoiceBot Graph       │
  │  (LangGraph)    │   │  (LangGraph)    │   │   (LangGraph)          │
  │                 │   │                 │   │                        │
  │ extract_text    │   │ detect_intent   │   │ load_session           │
  │ chunk_text      │   │   _emotion      │   │ detect_intent          │
  │ embed_chunks    │   │ retrieve_chunks │   │ handle_context_switch  │
  │ store_vectors   │   │ select_tone     │   │ check_missing_slots    │
  └────────┬────────┘   │ gen_response    │   │ ask_for_slots / gen    │
           │            └──────────┬──────┘   │ save_session           │
           │                       │          └───────┬────────────────┘
           ▼                       ▼                  ▼
  ┌────────────────┐   ┌───────────────────┐  ┌─────────────────────┐
  │   Pinecone     │   │    OpenAI LLM     │  │    Redis            │
  │ (vector store) │   │  (gpt-4o-mini)    │  │ (session memory)    │
  └────────────────┘   └───────────────────┘  └─────────────────────┘
```

---

### Where Intent and Emotion Are Used

| Stage                 | Intent Used For                     | Emotion Used For                 |
| --------------------- | ----------------------------------- | -------------------------------- |
| detect_intent_emotion | Route to correct response strategy  | Select empathy level             |
| select_tone           | Determines base communication style | Overrides tone (angry → URGENT)  |
| generate_response     | System prompt chosen based on tone  | Opening acknowledgement phrasing |
| voicebot routing      | Determines which slots to collect   | Escalation trigger if ANGRY      |

**Tone mapping (deterministic, no LLM needed):**

- COMPLAINT + ANGRY → URGENT (apologise + escalation path)
- COMPLAINT + FRUSTRATED → EMPATHETIC (acknowledge + resolve)
- QUESTION + NEUTRAL → FORMAL (direct answer)
- QUESTION + HAPPY → FRIENDLY (warm + direct)

---

### Document Upload Flow

```
1. Client sends POST /documents/upload with {userId, documentId, text, metadata}
2. FastAPI validates request via Pydantic
3. LangGraph ingestion_graph.ainvoke(initial_state) called
   a. node_extract_text   → validate & clean text
   b. node_chunk_text     → RecursiveCharacterTextSplitter (500 chars, 50 overlap)
   c. node_generate_embeddings → batch embed via OpenAI text-embedding-3-small
   d. node_store_vectors  → Pinecone upsert with userId+documentId namespace
4. Return {chunksCreated, documentId}
```

### User Query Flow

```
1. Client sends POST /query with {userId, query}
2. LangGraph query_graph.ainvoke(initial_state) called
   a. node_detect_intent_emotion → single LLM call → {intent, emotion, confidence}
   b. node_retrieve_chunks       → embed query → Pinecone cosine similarity → top-3
   c. node_select_tone           → rule table lookup (intent, emotion) → tone
   d. node_generate_response     → LLM call with tone-aware system prompt + context
3. Return {answer, intent, emotion, tone_used, retrieved_chunks, confidence}
```

---

### Key Design Decisions

**Embedding approach: OpenAI text-embedding-3-small**

- 1536-dimensional dense vectors
- Chosen over alternatives for: strong semantic recall on short passages, cost-effective ($0.02/1M tokens), no hosting overhead vs. local models
- Trade-off: latency ~100ms per batch; acceptable for async ingestion

**Top-K = 3**

- 3 chunks balances recall quality vs. prompt token cost
- Each chunk ~500 chars; 3 chunks ≈ 1,500 chars of context ≈ ~375 tokens
- Increase to 5–7 for longer, more complex documents

**When to use LLM vs. not:**

- USE LLM: intent/emotion detection, final answer generation
- DON'T use LLM: chunking (deterministic splitter), tone selection (rule table), slot routing (code logic), session persistence (Redis), vector search (Pinecone HNSW)

---

## Section C — Intent and Emotion

### How Intent is Detected

Single LLM call with a zero-shot structured prompt. Returns JSON with intent label + confidence. Avoids a separate fine-tuned model (adds complexity, maintenance burden, latency). Confidence < 0.6 triggers a clarification note appended to the answer.

### How Emotion is Detected

Same single LLM call as intent detection (batched for efficiency). The model reads linguistic cues (exclamations, negative words, intensifiers like "ridiculous") to classify emotion.

### Handling Low Confidence

- Threshold: `intent_confidence < 0.6` → fallback
- Still answer using retrieved context (don't refuse)
- Append: "I wasn't entirely sure what you were asking. Feel free to rephrase."
- Log low-confidence events for monitoring and fine-tuning data collection

### Response Style Changes by Emotion

| Emotion    | System Prompt Behaviour                                                       |
| ---------- | ----------------------------------------------------------------------------- |
| HAPPY      | Friendly, warm, conversational                                                |
| NEUTRAL    | Professional, factual, concise                                                |
| FRUSTRATED | Lead with acknowledgement ("I understand this is frustrating..."), empathetic |
| ANGRY      | Apologise first, escalation path offered, no excuses                          |

---

## Section D — Production Thinking

### Supporting Multiple Users

- All data namespaced by `userId` in Piecone metadata filters
- Redis session keys prefixed with `session:{sessionId}`
- FastAPI with `uvicorn --workers 4` (or gunicorn) for process-level concurrency
- Stateless API — any instance can serve any request

### Reducing Response Time

| Technique                            | Latency Saving      |
| ------------------------------------ | ------------------- |
| Async all I/O (asyncio throughout)   | 2–3× vs sync        |
| Intent + emotion in ONE LLM call     | ~200ms saved        |
| Pinecone HNSW index                  | Sub-10ms retrieval  |
| Redis session read (~1ms)            | No DB round-trip    |
| LLM response streaming (FastAPI SSE) | Perceived latency ↓ |
| Batch embeddings at ingestion        | Fewer API calls     |

### Reducing LLM Cost

| Technique                           | Cost Saving          |
| ----------------------------------- | -------------------- |
| gpt-4o-mini instead of gpt-4o       | ~15× cheaper         |
| Single LLM call for intent+emotion  | 1 call → 2 tasks     |
| Top-K=3 (not 10) → smaller context  | ~70% token reduction |
| Cache identical queries (Redis TTL) | Repeat Q → $0        |
| No LLM for tone/routing/chunking    | Pure code paths      |

---

## Section E — Edge Cases

### Wrong Data Retrieved (hallucination / irrelevant chunks)

- **Detection**: Cosine score threshold (< 0.5 → low confidence flag)
- **Mitigation**: If all retrieved chunks score < 0.5, return fallback message: "I couldn't find relevant information. Please check our help centre or contact support."
- **Prevention**: Hybrid search (BM25 + semantic) for better recall on exact-match queries

### Incorrect Intent

- **Detection**: Confidence score < 0.6
- **Mitigation**: Answer with context + append clarification offer to rephrase
- **Recovery**: User rephrases → next call re-classifies fresh

### Slow Response

- **Detection**: Middleware logs latency per request
- **Mitigation**:
  - LLM timeout set to 10s; on timeout → return: "Our system is temporarily busy. Please try again in a moment."
  - Tenacity retry (3×) with exponential backoff for transient failures
  - Streaming response endpoint (SSE) for perceived responsiveness
  - Alerting on P95 latency > 3s

---

## VoiceBot Architecture Note

### Components

- **FastAPI**: HTTP layer (POST /chat, POST /voice)
- **LangGraph**: State machine orchestrating all conversation logic
- **Redis**: Session storage (conversation history + slots per sessionId)
- **OpenAI gpt-4o-mini**: Intent detection + response generation

### Context Management

- Full conversation history stored in Redis (last N turns trimmed to control token cost)
- Slot values (loan_id, complaint_id) persisted across turns in same session
- Context switch detected by LLM → triggers slot reset in `handle_context_switch` node
- Session TTL = 1 hour (configurable)

### Production Scaling

- **Horizontal scaling**: Stateless FastAPI pods behind a load balancer (Redis handles shared session state)
- **Latency**: Redis read ~1ms, LLM ~800ms, total P50 < 1.5s
- **LLM failures**: tenacity retries → graceful fallback ("Connecting to agent")
- **STT failures**: return `{"error": "speech_not_understood"}` → client retries
- **Multiple concurrent users**: Each session is independent; Redis handles fan-out
- **Cost**: gpt-4o-mini + history trimming + caching common intents ≈ <$0.001/conversation
