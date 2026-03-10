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

## Tech Stack (100% Free Tier)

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

## 🚀 Local Setup

### Prerequisites
- Python 3.10+
- A free Groq API key from [console.groq.com](https://console.groq.com)

### 1. Clone & Install

```bash
cd guardrail-system
python -m venv venv

# Windows
venv\Scripts\activate

# macOS / Linux
source venv/bin/activate

pip install -r requirements.txt
```

### 2. Download the spaCy model (required by Presidio)

```bash
python -m spacy download en_core_web_lg
```

### 3. Set Environment Variables

```bash
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

### 4. Start the Backend

```bash
python main.py
```

The API will be available at **http://localhost:8000**.  
Swagger docs at **http://localhost:8000/docs**.

### 5. Start the Dashboard

In a separate terminal:

```bash
cd dashboard
streamlit run app.py
```

Dashboard opens at **http://localhost:8501**.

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

Toggle checks, adjust thresholds, or add keywords — **no redeploy needed**.

---

## 🌐 Free Deployment

### Backend — Railway.app

1. Push the `guardrail-system/` folder to a GitHub repo.
2. Go to [railway.app](https://railway.app) and create a new project from the repo.
3. Set the environment variable:
   ```
   GROQ_API_KEY=your_key_here
   ```
4. Railway will auto-detect the Python project. Set the start command:
   ```
   uvicorn main:app --host 0.0.0.0 --port $PORT
   ```
5. Deploy. Copy the public URL (e.g., `https://your-app.up.railway.app`).

### Dashboard — Streamlit Community Cloud

1. Push the repo to GitHub (if not already).
2. Go to [share.streamlit.io](https://share.streamlit.io).
3. Create a new app pointing to `dashboard/app.py`.
4. In **Advanced Settings → Secrets**, add:
   ```toml
   BACKEND_URL = "https://your-app.up.railway.app"
   ```
5. Deploy. The dashboard will connect to your Railway backend.

---

## 🔑 Environment Variables

| Variable       | Required | Description                              |
|----------------|----------|------------------------------------------|
| `GROQ_API_KEY` | Yes      | Free API key from console.groq.com       |
| `BACKEND_URL`  | No       | Backend URL for the dashboard (default: `http://localhost:8000`) |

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
