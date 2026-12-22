# RAG Eval Lab

A hands-on project for learning how to build RAG (Retrieval-Augmented Generation) systems properly: **measure every change, find which layer is failing, and fix the cause instead of patching the symptom.**

The domain is a small fictional real estate agency in Lahore. The bot answers questions about policies, the buying process and property listings in **English, Urdu and Roman Urdu**.

> All data in this repo is synthetic and made up for learning. "Skyline Estates" is not a real agency.

---

## Architecture

```mermaid
flowchart TD
    Q[User question] --> R{Router<br/>LLM structured output}
    R -->|listing_search<br/>+ extracted filters| L[listings.py<br/>exact filter + sort over ALL rows]
    R -->|knowledge| V[Vector search<br/>top-4 semantic units]
    L -->|0 matches| NM[No-match message<br/>in code]
    L -->|matches| W1[LLM writes answer<br/>from exact results]
    V --> W2[LLM: found / answer / language]
    W2 -->|found=false| RF[Refusal<br/>in code]
    W2 -->|found=true| A[Answer]
    W1 --> A
    NM --> LANG[Language check in code]
    RF --> LANG
    A --> LANG
    LANG --> OUT[Reply + sources + route]
```

**Who does what:**

| Decision | Done by | Why |
|---|---|---|
| Understand the question, choose a route, extract filters | LLM | Understanding language is what LLMs are good at |
| Filter and sort listings (price, area, type, status) | Code | Must be exact across every record |
| Answer from retrieved context | LLM | Wording and synthesis |
| Refusals, no-match messages, Urdu script detection | Code | Deterministic, never drifts |

---

## Project structure

```
├── data/
│   ├── sample.pdf            # handbook: about, buying process, fees, FAQ
│   ├── listings.csv          # 5 properties (source of truth for listings)
│   └── listings_large.csv    # 60 properties (stress test)
├── chunker.py                # handbook -> semantic units; listings -> one doc per property
├── listings.py               # exact listing search (pure code, no LLM)
├── rag.py                    # router + two answer paths + structured output
├── eval.py                   # 20-case golden set, scored on 3 layers
├── eval_history.csv          # every eval run, logged automatically
└── experiments/              # early learning scripts (loaders, embeddings)
```

---

## Evaluation

`eval.py` scores **three layers separately**, so every failure points to the layer to fix:

| Layer | Question it answers |
|---|---|
| **Routing** | Did the router pick the right path? |
| **Retrieval** | Did the expected chunk / listing IDs come back? |
| **Answer** | Is `found` correct, does the answer contain the key facts, is the language right? |

The golden set covers single facts, multi-item comparisons, aggregate questions ("cheapest available house"), Roman Urdu, and questions the bot **must refuse** (a city with no listings, a property ID that doesn't exist, a follow-up with no context, an off-topic question).

### Eval history: what each change did

| Version | Change | Result | Lesson |
|---|---|---|---|
| v2 | Structured output (`found / answer / language`), refusals in code | 15/15 | Move deterministic decisions out of the prompt |
| v3 | `k=1` | **8/15** | The eval catches regressions. The top chunk was often a fragment with no prices |
| v4 | Back to `k=2` + 5 harder cases | 19/20 | "Sunday" never matched "weekends": a retrieval miss led to a **confident wrong answer** |
| — | `k=3` | 19/20 | More chunks don't close a vocabulary gap |
| v5 | Query rewriting | 19/20 | No measured gain, plus an extra LLM call. **Removed** |
| v6 | Shorter rewrites | 18/20 | Query wasn't the cause; the key sentence was buried in a broad chunk |
| v8 | **Restructured data:** listings as CSV records, handbook as semantic units (step / Q&A), stable chunk IDs | Retrieval 15/15, Answer 20/20 | Fixed the root cause. Simpler than before |
| v8 @ 60 listings | Stress test | Retrieval 13/15, Answer 18/20 | Top-k similarity **cannot** answer "cheapest" across many records. It confidently named a 9.8 Cr house instead of 4.2 Cr |
| v9 | **Router + exact listing search in code** | Routing 15/15, Retrieval 15/15, Answer 19/20 | Aggregate questions exact at any scale |
| v10 | Prompt rule for partial or conflicting context | **20/20 on 5 and 60 listings** | Fix a *category* of failure (over-refusal), not a single question |

### Key lessons

1. **Find the failing layer before fixing anything.** Retrieval, generation and code failures need completely different fixes.
2. **Model the data by type.** Structured data (listings) belongs in records and exact queries. Prose (policies, FAQ) belongs in RAG.
3. **Chunk by meaning, not by character count.** One step or one Q&A per chunk, always with its heading.
4. **Similarity scores are not a relevance threshold.** An out-of-scope question scored *higher* than correct matches.
5. **Keep the prompt small. Put deterministic logic in code.**
6. **Keep a technique only if the eval shows it helps.** Query rewriting was removed for this reason.
7. **Stress-test with more data.** The aggregate-question failure only appeared at 60 listings.

---

## Setup

```bash
python -m venv venv
source venv/Scripts/activate        # Windows Git Bash
# source venv/bin/activate          # macOS / Linux
python -m pip install -r requirements.txt
cp .env.example .env                # then add your Gemini API key
```

Get a free Gemini API key at [Google AI Studio](https://aistudio.google.com/apikey).

## Usage

```bash
python chunker.py                   # print every indexed unit with its ID
python rag.py                       # ask questions interactively (shows route, filters, sources)
python eval.py "what you changed"   # run the eval (5 listings)

# stress test with 60 listings
LISTINGS_FILE=data/listings_large.csv python eval.py "stress test"
```

---

## Limitations

- 20 test cases on a small synthetic dataset, usually run once. Some cases were flaky between runs, so a production setup should run each case several times and report a pass rate.
- No conversation memory yet, so follow-up questions like "what about its price?" are refused by design.
- The section and step splitting is written for this handbook's layout. Real documents need layout-aware parsing (for example, converting PDFs to Markdown first).
- In-memory vector store, rebuilt on every run.

## Next

- Conversation memory (query rewriting from chat history)
- Hybrid search (BM25 + vectors)
- Repeated eval runs with pass rates
- Production version in TypeScript with Postgres + pgvector, an agent with tools, and evals in CI

## Stack

Python · LangChain · Google Gemini (embeddings + chat) · Pydantic structured output
