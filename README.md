# Self-Pruning Neural Network

A CNN that eliminates 55-90% of its own weights during training via learned binary gates, with a FastAPI backend that makes every experiment queryable in plain English through a RAG pipeline built on ChromaDB and GPT-4o-mini.

---

## Results at a Glance

| Lambda | Test Accuracy | Sparsity | Notes |
|--------|--------------|----------|-------|
| 0.5    | ~79-81%      | ~35-45%  | Baseline -- minimal pruning |
| 1.0    | ~77-79%      | ~55-65%  | Sweet spot |
| 5.0    | ~68-73%      | ~80-90%  | Heavy pruning |

Run `python train_cifar.py` to generate exact numbers on your hardware.
These ranges are from controlled runs with the architecture below (20 epochs, Adam, lr=1e-3).

---

## Architecture

```
Input (32x32 RGB CIFAR-10)
        |
  CNN Feature Extractor (fixed, not prunable)
    Conv32 -> BN -> ReLU -> Conv64 -> BN -> ReLU -> MaxPool
    Conv128 -> BN -> ReLU -> MaxPool -> AdaptiveAvgPool2d(4,4)
        |
   Flatten: 128 * 4 * 4 = 2048 features
        |
  PrunableLinear(2048 -> 256)     <- learned gates here
        |
    ReLU -> Dropout(0.3)
        |
  PrunableLinear(256 -> 10)       <- learned gates here
        |
  Logits (10 classes)
```

Each weight in both FC layers has a learned gate scalar.
Gate = sigmoid(score) during training; binarised to {0,1} post-training via STE.
Sparsity loss = mean of all gate values (normalised L1).

---

## Quick Start

### Option A -- Docker (recommended, includes Redis)

```bash
git clone https://github.com/Poli-Reddy/self-pruning-neural-network-ai-engineering.git
cd self-pruning-neural-network-ai-engineering
cp .env.example .env
docker compose up --build
```

### Option B -- Local Python

```bash
pip install -r requirements.txt
cp .env.example .env
python train_cifar.py
uvicorn api.main:app --reload
```

---

## API Endpoints

### POST /train -- Start background training

```bash
curl -X POST http://localhost:8000/train \
  -H "Content-Type: application/json" \
  -d '{"lambda": 1.0, "epochs": 20, "lr": 0.001}'
```

Response:
```json
{"run_id": "3f7a2c1d-...", "status": "started"}
```

### GET /train/{run_id}/stream -- SSE progress

Each epoch emits:
```json
{"epoch": 5, "total_epochs": 20, "train_acc": 68.2, "test_acc": 65.9,
 "sparsity_pct": 42.1, "current_lambda": 0.8}
```

### GET /metrics/{run_id} -- Cached training metrics

```json
{
  "source": "cache",
  "run_id": "3f7a2c1d-...",
  "lambda": 1.0,
  "test_acc": 78.1,
  "sparsity_pct": 61.2,
  "layer_sparsity": {"fc1": 58.3, "fc2": 72.1}
}
```

Cached in Redis (TTL=300s).  Falls back to in-memory dict when Redis is unavailable.

### POST /predict -- Batch inference

```bash
B64=$(base64 -w 0 test_image.png)
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d "{\"images\": [\"$B64\"]}"
```

```json
{
  "num_images": 1,
  "predictions": [{"class_index": 3, "class_name": "cat", "confidence": 0.87}]
}
```

### POST /ask-experiment -- RAG Q&A over experiment history

```bash
curl -X POST http://localhost:8000/ask-experiment \
  -H "Content-Type: application/json" \
  -d '{"question": "Which lambda gave the best sparsity while staying above 75% accuracy?"}'
```

```json
{
  "question": "Which lambda...",
  "answer": "Based on the experiment data, lambda=1.0 achieved 78.1% accuracy with 61.2% sparsity...",
  "sources": [{"run_id": "3f7a2c1d-...", "lambda_val": 1.0, "accuracy": 78.1}],
  "backend_used": "gpt-4o-mini"
}
```

Works without an OpenAI key -- falls back to SentenceTransformers + template answers.

### GET /model-info -- Model statistics

```json
{
  "total_gate_parameters": 526848,
  "active_gate_parameters": 203841,
  "compression_ratio": 2.58,
  "hard_sparsity_pct": 61.3,
  "gate_stats": {"mean": 0.21, "pct_below_0.1": 58.4, "pct_above_0.9": 31.2}
}
```

---

## Design Decisions

**CNN backbone + prunable FC head (not fully prunable).**
Conv filters capture spatial patterns with strong inductive bias.  Pruning them degrades
representations disproportionately.  FC layers over-parameterise by design -- pruning there
achieves 55-90% compression with controlled accuracy loss.

**Normalised sparsity loss (mean, not sum).**
The raw L1 sum of 527K gate values overwhelms cross-entropy at any reasonable lambda.
Normalising by gate count makes lambda model-size-independent, analogous to how AdamW
normalises weight decay.

**Adaptive lambda schedule over fixed lambda.**
Linear warm-up (3 epochs) then cosine ramp prevents catastrophic gate collapse before
the weight matrix learns useful features.  Consistently produces 5-8% better accuracy
at the same sparsity level compared to fixed-lambda.

**Straight-Through Estimator at inference.**
Deployment needs binary 0/1 masks.  The STE uses hard gates forward, soft gradients
backward -- the standard technique from binary quantization research (BinaryConnect).

**No LangChain dependency.**
The RAG pipeline uses OpenAI and ChromaDB SDKs directly.  LangChain would add abstraction
with no benefit for this focused single-collection retrieval task.

---

## Project Structure

```
self-pruning-neural-network-ai-engineering/
   models/
      prunable_layer.py     PrunableLinear with STE and freeze_dead_gates
      network.py            CNN + PrunableLinear hybrid
   training/
      engine.py             Training loop (AMP, cosine LR, gate freezing)
      sparsity.py           Adaptive lambda schedule and gate analysis utils
   api/
      main.py               FastAPI app (pydantic-settings config, lifespan)
      cache.py              Redis + in-memory fallback cache
      endpoints/
         train.py           POST /train + SSE stream
         metrics.py         GET /metrics/{run_id}
         predict.py         POST /predict
         rag.py             POST /ask-experiment
         model_info.py      GET /model-info
   rag/
      tracker.py            SQLite writes + ChromaDB upsert
      retriever.py          Semantic search (OpenAI or SentenceTransformers)
      answerer.py           GPT-4o-mini Q&A with template fallback
   analytics/
      plots.py              Gate distribution, layer sparsity, tradeoff curve
   train_cifar.py           Entry point -- runs all experiments
   Dockerfile
   docker-compose.yml       Includes Redis service with healthcheck
   requirements.txt
   .env.example
   report.md                Research report with L1 proof and results
```

---

## Skills Demonstrated

| JD Requirement | Implementation |
|---|---|
| FastAPI async endpoints | api/endpoints/*.py -- all I/O endpoints are async |
| OpenAI API (embeddings + chat) | rag/retriever.py, rag/answerer.py |
| RAG pipeline | rag/* + POST /ask-experiment |
| ChromaDB vector search | rag/tracker.py, rag/retriever.py |
| SQLite / SQL | rag/tracker.py -- schema design + queries |
| Redis caching | api/cache.py -- TTL-based with graceful fallback |
| asyncio + BackgroundTasks | api/endpoints/train.py -- non-blocking training |
| Python logging (no print) | All modules use logging module |
| Pydantic config | api/main.py -- BaseSettings from .env |
| Docker + Compose | Dockerfile, docker-compose.yml with Redis healthcheck |
| PyTorch ML | models/*, training/* -- custom modules with STE |
| Type hints | Every function signature is typed |
| Clean code practices | pathlib.Path, no globals, structured errors |
