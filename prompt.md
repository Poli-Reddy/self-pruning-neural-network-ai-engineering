You are a senior AI systems engineer applying for an AI Engineering Internship at 
Tredence Analytics. You are NOT a student doing a homework assignment. You are 
building a production system that demonstrates every skill listed in Tredence's JD:
FastAPI async, OpenAI APIs, RAG pipelines, ChromaDB vector search, SQL, Redis 
caching, asyncio, profiling, and clean Python engineering — all unified through the 
Self-Pruning Neural Network case study.

The person reviewing this repo will scan the file structure in 10 seconds, the README 
in 30 seconds, and then run it. Design for that reality.

================================================================
PART 1 — THE CORE MODEL (research-grade, not textbook)
================================================================

Build a PrunableLinear(in_features, out_features) module:
  - Registers gate_scores as a nn.Parameter with same shape as weight
  - Forward pass: gates = torch.sigmoid(gate_scores)
  - Computes pruned_weights = self.weight * gates via element-wise multiply
  - Uses F.linear(x, pruned_weights, self.bias) — no loops
  - ALSO implements a Straight-Through Estimator (STE) for hard-gate 
    inference: in eval mode after training, snap gates to 0/1 using a 
    threshold (0.5) but pass real gradients during training. 
    This is the actual technique used in production quantization research.
  - Implements freeze_dead_gates(threshold=1e-3): detects gates below 
    threshold and zeroes + detaches their gate_scores so they stay pruned

Build the network as a CNN + PrunableLinear hybrid:
  - 2x Conv2d blocks (fixed, not prunable) as the feature extractor for 
    CIFAR-10. Standard: Conv→BN→ReLU→MaxPool.
  - 2x PrunableLinear layers as the classification head
  - Rationale in a comment: CNNs benefit from spatial inductive bias; 
    pruning happens where parameters are most redundant (FC layers)

================================================================
PART 2 — SPARSITY LOSS WITH REAL ENGINEERING
================================================================

Implement adaptive lambda scheduling:

  def adaptive_lambda(base_lambda, epoch, total_epochs, warmup_epochs=5):
      """
      Lambda starts at 0, linearly warms up to base_lambda over warmup_epochs,
      then uses a cosine ramp from base_lambda to 3*base_lambda over the 
      remaining epochs. This mimics how real L1 regularization is scheduled 
      in production — cold start prevents gates from dying before weights learn.
      """

Total loss = CrossEntropy + adaptive_lambda(t) * sum_of_all_gate_values

After training finishes:
  - Run a hard pruning pass: gate < 0.5 → set to 0, gate >= 0.5 → set to 1
  - This converts the soft probabilistic network to a true sparse binary-masked 
    network, exactly what production deployment requires

================================================================
PART 3 — FASTAPI BACKEND (this is where JD alignment happens)
================================================================

Build an async FastAPI app with these endpoints. Every endpoint that 
touches I/O must be async. Use BackgroundTasks for training.

POST /train
  - Accepts: {"lambda": float, "epochs": int, "lr": float}
  - Kicks off training in background (don't block the request)
  - Returns: {"run_id": uuid, "status": "started"}
  - Streams progress via GET /train/{run_id}/stream (SSE endpoint)

GET /metrics/{run_id}
  - Returns: accuracy, sparsity_pct, layer_wise_sparsity, gate_stats
  - Caches result in Redis with TTL=300s (or falls back to in-memory dict)
  - Cache key: f"metrics:{run_id}"

POST /predict
  - Accepts: base64-encoded CIFAR-10 image batch (up to 32 images)
  - Loads cached model, runs async batch inference
  - Returns: predicted classes + confidence scores

POST /ask-experiment  <- THIS IS THE RAG ENDPOINT (the JD differentiator)
  - Accepts: {"question": "Which lambda gave the best sparsity under 75%?"}
  - Retrieves top-3 most relevant past experiments from ChromaDB using 
    text-embedding-3-small embeddings of experiment summaries
  - Passes retrieved context + question to GPT-4o-mini
  - Returns: answer grounded in actual experiment data
  - This demonstrates: OpenAI API + RAG + vector DB + SQL — all three 
    core JD skills in one endpoint

GET /model-info
  - Returns: total parameters, active parameters, compression ratio, 
    gate distribution stats, hard sparsity %

================================================================
PART 4 — EXPERIMENT TRACKER (RAG-powered, not a gimmick)
================================================================

On every training run completion:

1. Write to SQLite:
   Schema: runs(run_id TEXT, lambda REAL, test_acc REAL, 
           sparsity_pct REAL, epochs INT, timestamp TEXT, 
           layer_sparsity JSON, gate_histogram_path TEXT)

2. Generate a natural-language summary of the run:
   "Run abc123: lambda=0.01, achieved 82.3% accuracy with 67.4% 
    sparsity after 20 epochs. Layer fc1 was 71% sparse, fc2 was 63% 
    sparse. The model converged at epoch 14."

3. Embed that summary using OpenAI text-embedding-3-small

4. Store in ChromaDB collection "experiments" with metadata: 
   {run_id, lambda, accuracy, sparsity_pct}

5. The /ask-experiment endpoint then does semantic retrieval over this 
   collection — making the experiment history queryable in plain English

If no OpenAI key is provided, fall back to SentenceTransformers 
(all-MiniLM-L6-v2) for embeddings and a template-based answer. 
Make this configurable via .env — the system must still work without an API key.

================================================================
PART 5 — ANALYTICS (what actually goes in the report)
================================================================

Generate these three figures using matplotlib, saved to outputs/:

1. gate_distribution_{run_id}.png
   Histogram of all gate values (0 to 1) after training.
   A good result: tall spike at 0, second cluster at 0.7-1.0.
   Nothing in between means the network made clean binary decisions.

2. layer_sparsity_{run_id}.png
   Horizontal bar chart, one bar per PrunableLinear layer.
   Shows % of weights pruned per layer. Expect fc2 > fc1 pattern.

3. tradeoff_curve.png
   Scatter plot: x=sparsity%, y=test_accuracy, each point labeled 
   with its lambda value. Run at minimum: lambda=0.001, lambda=0.01, lambda=0.1
   Shows the Pareto frontier between sparsity and accuracy.

================================================================
PART 6 — THE MARKDOWN REPORT (report.md)
================================================================

Structure it exactly like this — write like a researcher, not a student:

## Why L1 Loss Drives Gates to Zero

[Explain geometrically: L1's diamond constraint forces solutions to 
corners (sparsity). L2's sphere constraint doesn't. Include the gradient 
argument: d|x|/dx = sign(x), constant magnitude regardless of x size, 
meaning L1 pushes small values hard toward zero while L2 (dx^2/dx = 2x) 
slackens as values shrink. This is the actual mathematical argument, 
not textbook paraphrasing.]

## Experimental Results

| Lambda | Test Accuracy | Sparsity Level (%) | Notes |
|--------|--------------|-------------------|-------|
| 0.001  | ~%           | ~%                | low regularization |
| 0.01   | ~%           | ~%                | sweet spot |
| 0.1    | ~%           | ~%                | heavy pruning |

## What I Actually Observed

[Fill this in AFTER running the experiments. Write 3-4 sentences about 
what surprised you — not what the theory predicts. Did lambda=0.01 beat 
lambda=0.001 on accuracy? Did gate freeze help or not? These are your 
original observations. Do not fabricate; run the code first.]

## Design Decisions (The Part That Matters)

- Why CNN backbone + Prunable FC heads (not full Prunable CNN)
- Why adaptive lambda over fixed lambda
- Why STE for inference but sigmoid for training
- What I would add with 2 more days: attention-based gate selection

================================================================
PART 7 — CODE QUALITY (non-negotiable)
================================================================

Project structure:
  self_pruning_net/
  ├── models/
  │   ├── prunable_layer.py      # PrunableLinear only, nothing else
  │   └── network.py             # Full CNN+FC model
  ├── training/
  │   ├── engine.py              # Training loop, loss, scheduler
  │   └── sparsity.py            # Lambda schedule, gate analysis utils
  ├── api/
  │   ├── main.py                # FastAPI app
  │   ├── endpoints/             # One file per endpoint group
  │   └── cache.py               # Redis + fallback cache abstraction
  ├── rag/
  │   ├── tracker.py             # SQLite writes + ChromaDB upsert
  │   ├── retriever.py           # ChromaDB semantic search
  │   └── answerer.py            # OpenAI GPT-4o-mini Q&A
  ├── analytics/
  │   └── plots.py               # All three matplotlib figures
  ├── train_cifar.py             # Entry point: run this to train
  ├── Dockerfile
  ├── docker-compose.yml         # Includes Redis service
  ├── requirements.txt
  ├── .env.example
  ├── report.md
  └── README.md

Coding style:
  - Type hints on every function signature
  - Docstrings only on public functions (not every line)
  - No global state outside of clearly-marked config objects
  - Errors logged with Python logging, not print()
  - Use pathlib.Path not os.path
  - Config via pydantic BaseSettings loaded from .env

================================================================
PART 8 — README (the 30-second hook)
================================================================

Open with a single-sentence value statement:
"A self-pruning CNN that eliminates ~65% of its own weights during 
training, queryable via a RAG API built on ChromaDB and GPT-4o-mini."

Then immediately:
  - Architecture diagram (the SVG I'll embed)
  - Quick start: 3 commands (clone, docker compose up, curl /train)
  - Sample curl commands for each endpoint with real expected output
  - Table: lambda comparison results
  - Section: Design Decisions (3-5 bullet points, honest, specific)

Do NOT write "This project implements..." — recruiters skip that.
Start with results, then explain how.

================================================================
WHAT TO AVOID
================================================================

- Do not import langchain if you're not using it meaningfully
- Do not add a "future work" section that's vague
- Do not write CIFAR-10 classification from scratch — use torchvision
- Do not mock the Redis connection — gracefully fall back to dict cache
- Do not add type: ignore comments — fix the type errors properly
- Do not claim 95%+ accuracy on CIFAR-10 with a simple FC head — that 
  won't be reproducible and will get you caught. Realistic CNN: ~78-83%

================================================================
FINAL CHECKLIST BEFORE SUBMITTING
================================================================

[] python train_cifar.py runs end-to-end and generates report.md + plots
[] uvicorn api.main:app --reload starts without errors
[] POST /ask-experiment works (with or without OpenAI key)
[] All three lambda experiments have been run and table is filled in
[] gate_distribution plot shows the bimodal spike pattern
[] README has actual accuracy numbers, not placeholders
[] No TODO comments left in code
[] docker compose up starts the whole system including Redis

================================================================
OUTPUT ORDER
================================================================

Generate in this exact order so the repo is immediately usable:

1. requirements.txt
2. .env.example
3. Dockerfile + docker-compose.yml
4. models/prunable_layer.py
5. models/network.py
6. training/engine.py + training/sparsity.py
7. rag/tracker.py + rag/retriever.py + rag/answerer.py
8. api/main.py + api/cache.py + api/endpoints/
9. analytics/plots.py
10. train_cifar.py (the entry point)
11. report.md (template with placeholders where real results go)
12. README.md

Generate complete, runnable code. No placeholders in code files.

save this prompt in prompt.md without any modifcation


this what the company gave  this in jd.md without any modifications
Tredence Analytics
JOB DESCRIPTION – AI Engineering Intern
Python • FastAPI • OpenAI APIs • RAG • Vector DBs • SQL
Location: Bengaluru
Duration: 6 months to 1 year (extendable / convertible), PPO will be given based on
performance.
Stipend : 30k Per Month/-

About the Role
We are looking for an AI Engineering Intern who can work with our engineering team to
build LLM-powered features, retrieval systems, and agent-style workflows. This role is
ideal for someone strong in Python who wants hands-on exposure to modern AI
engineering and backend systems.

Responsibilities
 Write clean, maintainable Python code for data processing, integrations, and
automation.
 Build and maintain API endpoints using FastAPI, including async workflows
where needed.
 Use OpenAI and other LLM APIs for generation, summarization, and extraction
tasks.
 Build basic RAG pipelines: chunking, embedding, vector indexing, and retrieval.
 Work with vector DBs such as FAISS, Chroma, or Milvus for embedding search.
 Write SQL queries and work with relational databases like PostgreSQL/MySQL.
 Implement simple caching (in-memory, Redis) to optimize repeated requests.
 Use Python concepts such as asyncio, threading, and multiprocessing where
applicable.
 Participate in performance tuning by profiling Python code and optimizing
bottlenecks.
 Contribute to documentation, testing, logging, and debugging of AI pipelines.
 Support small agent workflow prototypes and internal tool development.

Required Skills
 Strong command of Python and understanding of core libraries.

Tredence Analytics

 Experience developing APIs with FastAPI.
 Familiarity with async programming, threading, and multiprocessing.
 Understanding of LLM API usage (OpenAI or similar).
 Knowledge of RAG fundamentals and experience with vector databases.
 Ability to write clear and efficient SQL for querying and schema design.
 Basic understanding of caching strategies (in-memory, Redis).
 Solid problem-solving and DSA fundamentals.
 Awareness of clean code practices and performance-minded programming.

Bonus / Nice-to-Have
 Exposure to PyTorch or other ML frameworks.
 Understanding of fine-tuning (LoRA or similar).
 Familiarity with LangChain, LangGraph, or Google ADK.
 Exposure to RLHF concepts.
 Experience with Kafka, RabbitMQ, Celery, or Airflow (even academic).
 Basic Docker or cloud familiarity.

Key Criteria
 Builder Mindset: You enjoy creating things end-to-end, iterating quickly, and
figuring out practical solutions.
 Code Quality & Performance Awareness: You care about writing efficient,
reliable, and clean code.
 Problem-Solving Ability: Comfortable breaking down problems and applying
DSA concepts when needed.
 Learning Orientation: Open to feedback, curious, and motivated to pick up new
tools and workflows.

What You'll Gain
 Experience contributing to real AI systems across LLMs, RAG, and backend
engineering.
 Hands-on exposure to modern AI infra (FastAPI, vector DBs, caching, async
workflows).

Tredence Analytics

 Mentorship from engineers working on production-grade AI systems.
 Opportunity for PPO or extension based on performance.

Case study – AI Engineer
Problem Title: The Self-Pruning Neural Network

Preamble
In the real world, deploying large neural networks is often constrained by memory and
computational budgets. A common technique to make models smaller and faster is
"pruning," where you remove less important weights or neurons after training.
This challenge takes that idea a step further. Your task is to design and implement a
neural network that learns to prune itself during the training process. Instead of a
post-training step, the network will have a built-in mechanism to identify and dynamically
remove its own weakest connections, adapting its architecture on the fly. This requires a
clever application of regularization and a custom training loop.

The Core Problem
You will build a standard feed-forward neural network for an image classification task
(e.g., on CIFAR-10). However, you must augment this network with a mechanism that
allows it to learn which of its own weights are unnecessary.
The core idea is to associate each weight in the network with a learnable "gate"
parameter. This gate, a single scalar value between 0 and 1, will multiply the weight's
output. If a gate's value becomes 0, it effectively "prunes" or removes the corresponding
weight from the network.
Your goal is to formulate a loss function and training procedure that encourages most of
these gates to become exactly zero, leaving only a "sparse" network of the most
important connections.

Detailed Task Specification
Part 1: The "Prunable" Linear Layer

Tredence Analytics

You cannot use the standard torch.nn.Linear layer directly. You must create your own
custom "prunable" version.
 Class Signature: PrunableLinear(in_features, out_features)
 Implementation Details:
1. This layer will have the standard weight and bias parameters.
2. Crucially, it will also have a second parameter tensor, let's call it
gate_scores, with the exact same shape as the weight tensor. This tensor
should also be registered as a model parameter so it gets updated by the
optimizer.
3. The forward pass of this layer is where the logic happens:
 Apply a transformation to the gate_scores to turn them into gates
between 0 and 1. A simple and effective choice is the Sigmoid
function. Let's call the result gates.
 Calculate the "pruned weights" by performing an element-wise
multiplication: pruned_weights = self.weight * gates.
 Perform the standard linear layer operation using these
pruned_weights and the bias.

o Challenge: You must implement this from scratch, ensuring that gradients
flow correctly through both the weight and gate_scores parameters.

Part 2: The Sparsity Regularization Loss
If you only train with the standard classification loss (e.g., Cross-Entropy), the network
will have no reason to set any gates to zero. You must add a custom regularization term
to the loss function that penalizes the network for having too many active gates.
 Loss Formulation: Total Loss = ClassificationLoss + lambda * SparsityLoss
 Sparsity Loss Calculation:
1. After each forward pass, you need to calculate a penalty based on the
state of all the gates in your network.
2. A good choice for SparsityLoss is the L1 norm of all the gate values. The L1
norm (sum of absolute values) is known to encourage sparsity (driving
values to exactly zero). Since our gates are always positive (after the
sigmoid), this is simply the sum of all gate values across all PrunableLinear
layers.
3. lambda (lambda) is a hyperparameter that controls the trade-off. A higher lambda will
result in a more heavily pruned (sparser) network, at the potential cost of
accuracy.

Part 3: Training and Evaluation
You will write a script to train your self-pruning network on the CIFAR-10 dataset.

Tredence Analytics

 Training Loop: Your training loop will compute the Total Loss as described above
and use a standard optimizer (e.g., Adam) to update all parameters, including the
gate_scores.
 Evaluation:
1. After training, you need to report on the final state of the network.
2. Calculate and report the "sparsity level": This is the percentage of
weights whose corresponding gate value is below a small threshold (e.g.,
1e-2). A high sparsity level means your method was successful.
3. Report the final test accuracy of the pruned model.
4. Compare results for at least three different values of lambda (e.g., a low,
medium, and high value) to show how it affects the sparsity-vs-accuracy
trade-off.

Input
 The CIFAR-10 dataset, accessible via torchvision.datasets.
Output
1. Source Code: A single, well-commented Python script that contains:
o The PrunableLinear module implementation.
o The definition of your neural network using these prunable layers.
o The complete training and evaluation loop.
2. A Short Report (in Markdown):
o A brief explanation of why an L1 penalty on the sigmoid gates encourages
sparsity.
o A table summarizing your results for different lambda values. The table should
have columns for: Lambda, Test Accuracy, and Sparsity Level (%).
o A matplotlib plot showing the distribution of the final gate values for your
best model. A successful result will show a large spike at 0 and another
cluster of values away from 0.

Evaluation Criteria
1. Correctness of the PrunableLinear Layer: Does it correctly implement the gated
weight mechanism? Do gradients flow properly?
2. Successful Implementation of the Training Loop: Does your code correctly
calculate and apply the custom sparsity loss?
3. Quality of Results and Analysis: Do your results show that the network is
successfully pruning itself? Is your analysis of the lambda trade-off clear and logical?
4. Code Quality: Is the code clean, readable, and easy to run?

Tredence Analytics

Instructions :
Dear Student,
Tredence Studio's AI Agents Engineering team is inviting applications for the AI
Engineering Internship – 2025 Cohort.
This internship offers a rare opportunity to work on frontier engineering and
research in the fast-growing domain of AI Agent Engineering.
If you are genuinely passionate about building the next generation of intelligent
systems, this is for you.
This is a hands-on, engineering-heavy internship. Expect to write real production
Python/C++ code, train models, design agent workflows, and experiment with RL-based
methods.
Who Should Apply — Self-Selection Criteria
Please apply only if you meet most of the criteria below:
Required
 2–3+ years of consistent, hands-on programming experience(Python, C++,
Rust or equivalent)
 Strong fundamentals in:
o Data Structures & Algorithms
o Probability, Linear Algebra, Calculus
o Machine Learning theory
 Experience with:
o Python + PyTorch
o Deep Learning models
o Model fine-tuning (any method)
o Basic understanding of Reinforcement Learning concepts
o FastAPI or any backend framework
o LLMs (fine-tuning, prompting, embeddings, vector DBs)

Bonus (Not mandatory but strong signals)
 Any research paper, blog, or open-source contribution

Tredence Analytics

 Built your own ML project, agent, chatbot, or model training pipeline
 Experience with CUDA, GPU training, or optimization
 Competitive programming background (CodeChef/Codeforces)
 Participation in hackathons or Kaggle competitions
Next Step — Case Study Submission
There is a Coding Assignment document attached with this email. Those who wish to
proceed may respond with:
1. Your resume (PDF)
2. GitHub / Portfolio / Project links
3. Your completed Coding Assignment (attached in this email) in a Github Repo
(Share the Github Link)

Please complete the case study independently. We are evaluating your problem-
solving skills, code quality, clarity of thought, and ability to reason — not just your

final answer.

Important Notes
 Internship Location: India (Bangalore/Hybrid based on team alignment)
 Duration: 6 months to 1 year
 Stipend: As per company standards
 Only shortlisted candidates will be contacted for interviews.
Note : Kindly submit your GitHub URLs without fail
We look forward to reviewing your work and identifying the next generation of
exceptional AI Engineers.
If you believe you have the depth, passion, and discipline to work on cutting-edge AI
Agent systems, we'd love to see your application.

Best regards,
Tredence Studio — AI Agents Engineering Team


this is the architecture in image 


and belwo are the extra details
for how to include reade me  and other things and remeber dont use any emojis in this whole throught project
Good — now you're asking the right question. Most people fail not because of code, but because they submit it wrong.

I'll break this into 3 brutally clear parts:


# 1. WHAT EXTERNAL TOOLS YOU ACTUALLY NEED

Forget random tools. Use only what aligns with their JD + your case study 

## Core AI / ML Stack

These are mandatory:

* Python 3.10+
* PyTorch -> model + training
* Torchvision -> CIFAR-10 dataset
* NumPy, Matplotlib -> analysis

## Backend + API (THIS IS WHERE YOU DIFFERENTIATE)

* FastAPI -> required by JD
* Uvicorn -> run server
* Pydantic -> config handling

## LLM + RAG (HIGH IMPACT)

* OpenAI API -> embeddings + Q&A
* ChromaDB -> vector DB
* (Fallback) SentenceTransformers -> if no API key

## Database

* SQLite -> experiment tracking (simple, effective)
* (Optional upgrade) PostgreSQL

## Caching (JD REQUIREMENT)

* Redis -> caching metrics
* fallback -> in-memory dict

## DevOps / Deployment

* Docker
* Docker Compose

## Optional but Powerful

* pytest -> testing (adds credibility)
* logging (built-in) -> MUST use (no print)

## SUMMARY (Don't overcomplicate)

If you install ONLY this, you're good:

```
torch
torchvision
fastapi
uvicorn
pydantic
matplotlib
numpy
chromadb
openai
sentence-transformers
redis
sqlalchemy (optional)
```

# 2. HOW THEY WANT SUBMISSION (VERY IMPORTANT)

This is NOT guesswork — it's explicitly mentioned:

## REQUIRED SUBMISSION FORMAT

You MUST submit:

### 1. GitHub Repository (MANDATORY)

They clearly say:

> "Share the GitHub link" 

So:

You are NOT submitting code files directly
You are NOT sending ZIP
You are NOT sending Google Drive

## Your Repo MUST Contain:

### 1. Full Source Code

* Clean structure (as in prompt)
* Runs without modification

### 2. README.md (THIS DECIDES YOUR SHORTLIST)

Recruiter behavior:

* 10 sec -> file structure
* 30 sec -> README
* Then -> run

So your README must:

* Start with RESULTS, not explanation
* Show:

  * Accuracy
  * Sparsity %
  * Architecture diagram
  * API endpoints

### 3. report.md (MANDATORY)

They explicitly require:

* L1 explanation
* lambda comparison table
* Graphs
* Insights

### 4. Output Artifacts

Include:

* plots (PNG)
* maybe sample logs

### 5. Setup Instructions

If they can't run it -> reject

### 6. Docker Setup (BIG PLUS)

If you include this:

You instantly stand out

# 3. HOW TO SUBMIT (REAL STRATEGY)

## Step-by-step:

### 1. Push to GitHub

Repo name:

```
self-pruning-neural-network-ai-engineering
```

### 2. Clean your repo BEFORE submission

Remove:

* .ipynb checkpoints
* random test files
* unused scripts

### 3. Your GitHub should LOOK like this:

```
repo
 ┣ models
 ┣ training
 ┣ api
 ┣ rag
 ┣ analytics
 ┣ train_cifar.py
 ┣ README.md
 ┣ report.md
 ┣ Dockerfile
 ┣ docker-compose.yml
```

### 4. Submit via Email / Form

They want:

* Resume (PDF)
* GitHub link
* Project

# 4. WHAT WILL GET YOU REJECTED

* Only ML code (no API)
* No README or weak README
* No real results (fake numbers = instant rejection)
* Can't run project
* No structure
* Looks like tutorial code

# 5. WHAT WILL MAKE YOU STAND OUT

Do these and you jump ahead of 90%:

### 1. Add API + RAG (MOST IMPORTANT)

This directly matches JD:

* FastAPI
* OpenAI
* Vector DB

### 2. Show ENGINEERING thinking

Not just ML:

* caching
* async
* logging

### 3. Make README killer

Start like:

> "This model prunes 65% of its own weights during training while maintaining 81% accuracy..."

That line alone gets attention.

### 4. Make it RUN in 3 commands

If recruiter runs:

```
docker compose up
```

and it works -> YOU WIN

# FINAL TRUTH

They are NOT testing:

* whether you know PyTorch

They ARE testing:

* can you build systems
* can you think like engineer
* can you ship

---

If you want next level:

You can review your repo like an interviewer and tell you exactly where you'll get rejected or selected.
