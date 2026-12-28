# RAG Eval Lab

A hands-on project for learning how to build RAG (Retrieval-Augmented Generation) systems properly: **measure every change, find which layer is failing, and fix the cause instead of patching the symptom.**

The domain is a small fictional real estate agency in Lahore. The bot answers questions about policies, the buying process and property listings in **English, Urdu and Roman Urdu**, and handles follow-up questions in a conversation.

> All data in this repo is synthetic and made up for learning. "Skyline Estates" is not a real agency.

---

## Architecture

```mermaid
flowchart TD
    Q[User message + chat history] --> C[Condense<br/>follow-up to standalone question]
    C --> R{Router<br/>LLM structured output}
    R -->|listing_search<br/>+ extracted filters| L[src/listings.py<br/>exact filter + sort over ALL rows]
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
| Resolve follow-ups ("is it negotiable?") into standalone questions | LLM | Only step that sees chat history; everything after it is unchanged |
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
├── src/
│   ├── config.py             # every setting, read from the environment once and validated
│   ├── chunker.py            # handbook -> semantic units; listings -> one doc per property
│   ├── listings.py           # exact listing search (pure code, no LLM)
│   ├── hybrid.py             # hand-written BM25 + Reciprocal Rank Fusion
│   ├── retrieval.py          # vector search (+ optional hybrid); built explicitly, never on import
│   ├── prompts.py            # prompt templates, structured-output schemas, fixed replies
│   └── pipeline.py           # memory (condense) -> router -> two answer paths; create_pipeline()
├── evals/
│   ├── cases.py              # 31-case golden set (incl. multi-turn), shared by both evals
│   ├── eval.py               # end-to-end eval, scored on 3 layers (uses chat calls)
│   ├── retrieval_eval.py     # retrieval only: vector vs hybrid, recall@k + MRR (embeddings only)
│   ├── eval_history.csv      # every eval run, logged automatically
│   └── retrieval_history.csv # every retrieval eval run
├── chat.py                   # interactive chat in the terminal
└── experiments/              # early learning scripts, kept as history (embed.py uses a removed function)
```

**Design rules:** nothing in `src/` reads environment variables except `config.py`; importing any module does no work (the index is built only by `create_pipeline()` / `create_retriever()`); `listings.py` and `hybrid.py` are pure code with no API calls.

---

## Evaluation

`evals/eval.py` scores **three layers separately**, so every failure points to the layer to fix:

| Layer | Question it answers |
|---|---|
| **Routing** | Did the router pick the right path? |
| **Retrieval** | Did the expected chunk / listing IDs come back? |
| **Answer** | Is `found` correct, does the answer contain the key facts, is the language right? |

The golden set covers single facts, multi-item comparisons, aggregate questions ("cheapest available house"), Roman Urdu, questions the bot **must refuse** (a city with no listings, a property ID that doesn't exist, a follow-up with no context, an off-topic question), **keyword-heavy** questions (rare exact terms, IDs inside Roman Urdu), and **multi-turn conversations**: follow-ups that must be resolved from history, and new topics that must **not** inherit the previous one (context bleeding).

Network or API failures are retried once, and anything that still fails is reported as `ERR`, separately from quality scores.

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
| v11 | **Conversation memory:** condense step + 6 multi-turn cases | Routing 17/18, Answer 24/26 | Memory and context-bleeding cases passed. One failure was a **wrong test expectation**: the bot's answer was better than expected. The other was the v10 rule lost when a file was replaced |
| v11.1 | Restored the v10 rule, corrected the test | **Routing 17/17, Retrieval 20/20, Answer 25/25** (+1 network error) | Check `git diff` after replacing files. Separate infrastructure errors from quality failures |
| v12 | **Hybrid search:** hand-written BM25 + Reciprocal Rank Fusion, plus `retrieval_eval.py` (vector vs hybrid, no chat calls) | Vector 12/12, hybrid **11/12** on 5 listings; both 12/12 on 60 | Hybrid lost "Sunday": BM25 never matched "visits" (no stemming), so it only added noise, and fusion pushed the correct vector hit out of the top 4 |
| v13 | 5 keyword-heavy cases (basement, dedicated parking, video tours, shortlist, `SK-102` in Roman Urdu) | Retrieval-only: vector **17/17** (MRR 0.93) on 5 and 60 listings; hybrid 16/17 and 17/17. Full eval: **Routing 22/22, Retrieval 25/25, Answer 31/31** | Vector already finds exact IDs and rare terms, because the chunks are clean (v8). Hybrid kept as an option (`RETRIEVAL_MODE=hybrid`); **vector is the default** |
| v14 | **Restructure, no behaviour change:** `src/` + `evals/`, one validated `config.py`, `rag.py` split into `prompts` / `retrieval` / `pipeline`, no import side effects | Retrieval-only identical to v13 (vector 17/17, hybrid 16/17). Full eval: **Routing 22/22, Retrieval 25/25, Answer 31/31** | Refactor behind a green eval: same chunk IDs and same scores prove nothing broke |

### Key lessons

1. **Find the failing layer before fixing anything.** Retrieval, generation and code failures need completely different fixes.
2. **Model the data by type.** Structured data (listings) belongs in records and exact queries. Prose (policies, FAQ) belongs in RAG.
3. **Chunk by meaning, not by character count.** One step or one Q&A per chunk, always with its heading.
4. **Similarity scores are not a relevance threshold.** An out-of-scope question scored *higher* than correct matches.
5. **Keep the prompt small. Put deterministic logic in code.**
6. **Keep a technique only if the eval shows it helps.** Query rewriting was removed for this reason.
7. **Stress-test with more data.** The aggregate-question failure only appeared at 60 listings.
8. **Evals can be wrong too.** Before changing the system, check whether the expectation is right.
9. **Memory is one step at the front.** Rewrite follow-ups into standalone questions and keep the rest of the pipeline unchanged. Test that new topics don't inherit old context.
10. **Fusion can't improve a retriever that is already right; it can only add noise.** Add hybrid search when the eval shows vector search missing exact terms, not by default.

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
# run from the project folder
python -m src.chunker                         # print every indexed unit with its ID (no API calls)
python chat.py                                # chat (shows standalone rewrite, route, filters, sources; 'new' resets)
python -m evals.eval "what you changed"       # full eval (5 listings)
python -m evals.retrieval_eval "change"       # retrieval only: vector vs hybrid, no chat calls

# settings come from the environment (see src/config.py and .env.example)
RETRIEVAL_MODE=hybrid python -m evals.eval "..."                   # hybrid retrieval (default: vector)
LISTINGS_FILE=data/listings_large.csv python -m evals.eval "stress test"   # 60 listings
```

---

## Limitations

- 31 test cases on a small synthetic dataset, usually run once. Some cases were flaky between runs, so a production setup should run each case several times and report a pass rate.
- Multi-turn cases use fixed history. Long conversations (beyond the last 3 turns) are not tested.
- The section and step splitting is written for this handbook's layout. Real documents need layout-aware parsing (for example, converting PDFs to Markdown first).
- In-memory vector store, rebuilt on every run.

## Structure checklist (carry into the production version)

These started as shortcuts in the flat lab and were fixed in v14. The TypeScript product should have them from day one:

- [x] **Separate modules:** `prompts`, `retrieval` and `pipeline` instead of one `rag.py` doing everything.
- [x] **No import side effects:** the index and API clients are built only by `create_pipeline()` / `create_retriever()`.
- [x] **One config module:** `src/config.py` reads and validates every setting; nothing else reads the environment.
- [x] **Folder layout:** `src/`, `evals/`, `data/`.
- [ ] **Evals in CI:** not done here (needs an API key secret and costs calls). Start the product with the retrieval eval in CI.

## Next

- Repeated eval runs with pass rates
- Production version in TypeScript with Postgres + pgvector, an agent with tools, and evals in CI

## Stack

Python · LangChain · Google Gemini (embeddings + chat) · Pydantic structured output