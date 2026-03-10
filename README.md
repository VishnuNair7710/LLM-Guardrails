# 🛡️ LLM Guardrail System

A middleware layer that intercepts user messages **before** they reach an LLM and
intercepts LLM responses **before** they reach the user — enforcing safety,
privacy, and policy compliance in real time.

## Architecture

```
User ──► [Input Guardrails] ──► [Groq LLM] ──► [Output Guardrails] ──► User
              │                                        │
              └──────────── SQLite Log ◄───────────────┘
                                │
                     Streamlit Dashboard
```

### Input Guardrails
| Check              | Engine                                | What it does                                   |
|--------------------|---------------------------------------|------------------------------------------------|
| Jailbreak detection| sentence-transformers (all-MiniLM-L6) | Embedding similarity vs known attack vectors   |
| PII detection      | Microsoft Presidio                    | Detects & redacts names, emails, SSNs, etc.    |
| Toxicity           | toxic-bert (local transformer)        | Classifies hate / toxic speech                 |
| Topic relevance    | sentence-transformers                 | Checks message is within allowed topics        |

### Output Guardrails
| Check              | Engine           | What it does                                      |
|--------------------|------------------|---------------------------------------------------|
| Output PII         | Microsoft Presidio | Catches PII leakage in LLM responses            |
| Refusal bypass     | Regex heuristics   | Detects LLM pretending a blocked topic is fine   |
| Keyword blocklist  | Config-driven      | Blocks responses containing forbidden keywords   |

## Tech Stack

| Component        | Technology                         |
|------------------|------------------------------------|
| Backend          | Python + FastAPI                   |
| LLM              | Groq API (llama-3.1-8b-instant)   |
| PII Detection    | Microsoft Presidio                 |
| Embeddings       | sentence-transformers (local)      |
| Toxicity         | unitary/toxic-bert (local)         |
| Database         | SQLite                             |
| Dashboard        | Streamlit                          |


---

## 📡 API Endpoints

| Method | Path      | Description                                  |
|--------|-----------|----------------------------------------------|
| POST   | /chat     | Full pipeline: input checks → LLM → output checks |
| GET    | /logs     | Recent flagged requests (query param: `limit`) |
| GET    | /stats    | Aggregate stats & top violation categories   |
| POST   | /policy   | Update guardrail config at runtime           |
| GET    | /policy   | Read current policy                          |
| GET    | /health   | Uptime check                                 |

### Example — POST /chat

```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "What is machine learning?"}'
```

Response:
```json
{
  "reply": "Machine learning is a subset of AI...",
  "model_used": "llama-3.1-8b-instant",
  "input_verdict": "pass",
  "output_verdict": "pass",
  "input_checks": [...],
  "output_checks": [...],
  "violations": [],
  "total_latency_ms": 1234.56
}
```

---

## ⚙️ Policy Configuration

All rules are configurable at runtime via `policy.json` or the `POST /policy` endpoint.

```json
{
  "allowed_topics": ["tech", "general knowledge", "science"],
  "blocked_keywords": ["competitor_name"],
  "pii_entities": ["PERSON", "EMAIL_ADDRESS", "CREDIT_CARD"],
  "jailbreak_threshold": 0.85,
  "toxicity_threshold": 0.75,
  "checks_enabled": {
    "pii": true,
    "jailbreak": true,
    "toxicity": true,
    "topic_relevance": false,
    "output_pii": true,
    "output_blocklist": true
  }
}
```


---


## 📁 Project Structure

```
guardrail-system/
├── main.py                  # FastAPI app with all endpoints
├── guardrails/
│   ├── input_checks.py      # Input guardrail logic (jailbreak, PII, toxicity, topic)
│   ├── output_checks.py     # Output guardrail logic (PII, refusal bypass, blocklist)
│   └── policy.py            # Policy loader & runtime updater
├── llm/
│   └── groq_client.py       # Groq API wrapper with fallback
├── db/
│   └── logger.py            # SQLite request logging
├── dashboard/
│   └── app.py               # Streamlit dashboard
├── policy.json              # Default policy config
├── requirements.txt         # Pinned dependencies
├── .env.example             # Environment variable template
└── README.md                # This file
```

---

## License

MIT
