# FieldOps-Agentic Engine

A voice-activated, agentic decision-support system for field network technicians —
built as a proof-of-concept demonstrating an end-to-end Generative AI + Systems
Engineering stack for telecom infrastructure operations.

A technician says a wake phrase, asks a question about a piece of network
equipment ("RTR-8891 is showing high packet loss, what do I do?"), and the
system: transcribes the query at the edge, routes it through a LangGraph
multi-agent workflow that pulls live network topology from a Neo4j knowledge
graph, classifies severity with a PyTorch model, and returns a structured,
cached Next-Best-Action payload — safety warnings included.

## Architecture

```
┌────────────────┐     wake word +     ┌──────────────────┐
│  Edge Device    │────audio capture───▶│  Whisper (local)  │
│  (voice.py)     │                     │  transcription    │
└────────────────┘                     └────────┬──────────┘
                                                  │ text query
                                                  ▼
                                       ┌────────────────────┐
                                       │  FastAPI Gateway    │
                                       │  (main.py)          │
                                       │  /api/v1/dispatch   │
                                       └──────────┬──────────┘
                                                  │
                                     ┌────────────▼────────────┐
                                     │   Redis Cache Check      │
                                     │   (hash of query text)   │
                                     └────────────┬────────────┘
                                        hit │            │ miss
                                            ▼            ▼
                                     return cached   ┌───────────────────┐
                                                      │ LangGraph Engine   │
                                                      │ (agent.py)         │
                                                      │                    │
                                                      │ extract_entities   │
                                                      │       │            │
                                                      │       ▼            │
                                                      │     router         │
                                                      │   /       \        │
                                                      │ escalate  auto     │
                                                      │   │        │       │
                                                      │   │   graph_retrieval (Neo4j)
                                                      │   │        │       │
                                                      │   │   severity (PyTorch)
                                                      │   │        │       │
                                                      │   │    action (LLM)│
                                                      │   ▼        ▼       │
                                                      │  END       END     │
                                                      └────────────────────┘
```

## Repository Structure

```
fieldops-agentic-engine/
├── .env.example                # Environment variable template
├── .github/
│   └── workflows/
│       └── ci.yml              # Lint -> test -> docker build pipeline
├── Dockerfile                  # FastAPI gateway container image
├── docker-compose.yml          # Networks api + neo4j + redis
├── README.md
├── requirements.txt
├── data/
│   └── mock_telemetry.csv      # Mock unstructured network telemetry logs
├── src/
│   ├── config.py               # Typed, centralized settings (pydantic-settings)
│   ├── etl.py                  # Pandas ETL -> Neo4j knowledge graph loader
│   ├── voice.py                # Edge wake-word + Whisper transcription service
│   ├── agent.py                # LangGraph multi-agent decision engine
│   ├── main.py                 # FastAPI gateway + Redis caching layer
│   ├── graph_db/
│   │   └── neo4j_client.py     # Neo4j driver wrapper + domain queries
│   ├── cache/
│   │   └── redis_client.py     # Redis-backed dispatch response cache
│   └── models/
│       └── severity_model.py   # PyTorch severity classifier
└── tests/
    └── test_agent.py           # Unit tests for router/extraction/severity logic
```

## Prerequisites

* Python 3.11+
* Docker & Docker Compose
* An OpenAI API key (for `gpt-4o-mini` orchestration)
* A microphone-equipped device for `voice.py` (optional — the API/agent can
  be exercised independently via `curl`/`pytest` without any audio hardware)

## Quickstart

1. **Configure environment**

   ```bash
   cp .env.example .env
   # edit .env and set OPENAI_API_KEY, NEO4J_PASSWORD, etc.
   ```

2. **Start infrastructure (Neo4j, Redis, API gateway)**

   ```bash
   docker compose up --build
   ```

3. **Load the mock knowledge graph**

   ```bash
   python3 -m venv .venv && source .venv/bin/activate
   pip install --upgrade pip
   pip install -r requirements.txt
   python -m src.etl --csv data/mock_telemetry.csv
   ```

4. **Query the gateway directly**

   ```bash
   curl -X POST http://localhost:8000/api/v1/dispatch \
     -H "Content-Type: application/json" \
     -d '{"query_text": "RTR-8891 is showing high packet loss, what should I do?"}'
   ```

5. **(Optional) Run the edge voice service** on a machine with a microphone:

   ```bash
   pip install --upgrade pip setuptools wheel
   pip install -r requirements-voice.txt
   python -m src.voice
   ```

   These are separate from `requirements.txt` because pyaudio/openwakeword/
   whisper are heavy, native-build dependencies only needed on the actual
   edge device — keeping them out of the core install avoids build
   failures on machines (or Docker images) that never touch a microphone.

   The default wake word is **"Hey Jarvis"** (`WAKE_WORD_MODEL=hey_jarvis`),
   one of openWakeWord's pretrained models (`alexa`, `hey_mycroft`,
   `hey_jarvis`, `hey_rhasspy`, `timer`, `weather`). Model files are
   downloaded automatically on first run.

   **Custom wake word (e.g. "Hey FieldOps").** openWakeWord has no
   pretrained "Hey FieldOps" model, so it must be trained:

   1. Open the official training notebook
      ([`notebooks/automatic_model_training.ipynb`](https://github.com/dscripka/openWakeWord/tree/main/notebooks)
      or the linked Google Colab) and set the target phrase to `hey field ops`.
      It generates synthetic speech clips with a TTS model, augments them
      with noise/reverb, and trains a small classifier (a free Colab GPU
      is enough).
   2. Export the trained model as **ONNX** (`hey_fieldops.onnx`) — the voice
      service runs openWakeWord with the ONNX runtime on every platform.
   3. Copy it to the edge device and point the service at the file:
      `WAKE_WORD_MODEL=/path/to/hey_fieldops.onnx`.
   4. Tune detection: if you get false triggers or misses, adjust
      `WAKE_WORD_THRESHOLD` in `src/voice.py` (default `0.5`).

6. **Run tests**

   ```bash
   pytest tests/ -v
   ```

## Design Notes / Production Considerations

* **Router node** currently uses keyword + missing-entity heuristics for
  escalation; a production version would likely add a lightweight
  classifier or LLM-based intent check with human-reviewed thresholds.
* **Severity model** ships with randomly initialized PyTorch weights
  blended with a deterministic heuristic, since no labeled training data
  is available in this POC — the inference contract (`TelemetryFeatures`
  in, `(SeverityLabel, confidence)` out) is what a trained model would
  plug into unchanged.
* **Neo4j writes** prefer an APOC-based conditional upsert with an
  automatic fallback to a two-statement MERGE for environments without
  the APOC plugin installed.
* **Redis cache** keys are SHA-256 hashes of normalized query text with a
  configurable TTL; cache failures degrade gracefully to a live agent run
  rather than failing the request.
* **Secrets** are never hardcoded — all credentials flow through
  `pydantic-settings` from environment variables / `.env`, which is
  git-ignored.
