# PolicyLense

**An agentic RAG assistant for Home Credit India policies and RBI regulations.**

PolicyLense answers questions about lending policies and RBI regulations. Customers and officials get short, cited answers instead of searching through PDFs. Every answer is built only from the source documents and checked against them before it's shown. If the documents don't support an answer, PolicyLense says so instead of guessing.

It's more than a simple "embed and retrieve" chatbot. PolicyLense:

1. Classifies each question and picks a retrieval strategy that suits it.
2. Rewords casual questions into the documents' own terms before searching.
3. Combines keyword search (BM25) and meaning-based search (embeddings), then reranks the results with a cross-encoder.
4. Refuses to answer when retrieval confidence is too low.
5. Has a second LLM pass fact-check every answer, and refuses to show answers it can't verify.
6. Shows only the sources the answer actually cites, with correct page numbers.

---

## Table of contents

- [Why not a standard RAG chain?](#why-not-a-standard-rag-chain)
- [Architecture at a glance](#architecture-at-a-glance)
- [How a question is answered](#how-a-question-is-answered)
  - [1. Query classification](#1-query-classification)
  - [2. Retrieval](#2-retrieval)
  - [3. Reranking](#3-reranking)
  - [4. Confidence gate](#4-confidence-gate)
  - [5. Generation](#5-generation)
  - [6. Grounding check](#6-grounding-check)
  - [7. Response formatting](#7-response-formatting)
- [Ingestion: building the indexes](#ingestion-building-the-indexes)
- [Backend API and web UI](#backend-api-and-web-ui)
- [Document corpus](#document-corpus)
- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [Configuration](#configuration)
- [Setup and running](#setup-and-running)
- [Testing](#testing)
- [Evaluation](#evaluation)
- [Design decisions and lessons learned](#design-decisions-and-lessons-learned)
- [Future improvements](#future-improvements)

---

## Why not a standard RAG chain?

One retrieval strategy doesn't suit every kind of question:

| Question | What it needs |
|---|---|
| *"Who is the Grievance Redressal Officer and how can they be contacted?"* | Exact keyword matching on names and terms |
| *"Explain HCIN's approach to fair treatment of borrowers"* | Understanding of a concept, not a single keyword |
| *"If a complaint about penal charges isn't resolved, what's the escalation path, and what are the fair practice rules on those charges?"* | Information joined up from several unrelated parts of the corpus |
| *"Can I complete KYC without visiting a branch?"* | Casual wording translated into regulatory terms ("non-face-to-face", "V-CIP") |

PolicyLense sorts each question into one of three types and sends it down a retrieval path built for that type. Every path shares the same reranking, confidence and verification steps.

---

## Architecture at a glance

The pipeline is a LangGraph `StateGraph`. Each box below is a node, and a line that splits shows a routing decision.

```text
                          ┌───────────────────────────┐
                          │       User question       │
                          └─────────────┬─────────────┘
                                        │
                                        ▼
                          ┌───────────────────────────┐
                          │       classify_query      │
                          │   LLM picks a query type  │
                          └─────────────┬─────────────┘
                                        │
            ┌───────────────────────────┼───────────────────────────────┐
            │ specific_ref              │ conceptual                    │ multi_hop
            │                           ▼                               ▼
            │             ┌───────────────────────────┐   ┌───────────────────────────┐
            │             │       retrieve_hyde       │   │     retrieve_multihop     │
            │             │    write a hypothetical   │   │       split into 2-4      │
            │             │       answer passage      │   │  sub-questions, retrieve  │
            │             └─────────────┬─────────────┘   │    and rerank each one    │
            │                           │                 └─────────────┬─────────────┘
            └───────────────────────────┤                               │
                                        ▼                               │
                          ┌───────────────────────────┐                 │
                          │      retrieve_direct      │                 │
                          │    rewrite query, then    │                 │
                          │    BM25 + dense search,   │                 │
                          │       fused with RRF      │                 │
                          └─────────────┬─────────────┘                 │
                                        │                               │
                                        ▼                               │
                          ┌───────────────────────────┐                 │
                          │           rerank          │                 │
                          │ cross-encoder, keep top 5 │                 │
                          └─────────────┬─────────────┘                 │
                                        │                               │
                                        ▼                               │
                          ┌───────────────────────────┐                 │
                          │      confidence_gate      │                 │
                          │  direct/HyDE: best >= 0.4 │  rerank skipped │
                          │   multi-hop: avg >= 0.25  │◄────────────────┘
                          └─────────────┬─────────────┘
                                        │
            ┌───────────────────────────┤
            │ score too low             │ score high enough
            ▼                           ▼
 ┌─────────────────────┐  ┌───────────────────────────┐
 │       abstain       │  │          generate         │
 │    polite refusal   │  │ answer from context only, │
 └──────────┬──────────┘  │    cite every claim [n]   │
            │             └─────────────┬─────────────┘
            │                           │
            │                           ▼
            │             ┌───────────────────────────┐
            │             │      grounding_check      │
            │             │   LLM fact-checks claims  │
            │             └─────────────┬─────────────┘
            │                           │
            │                           ▼
            │             ┌───────────────────────────┐
            │             │      format_response      │
            └────────────►│ grounded: answer, sources │
                          │    ungrounded: refusal    │
                          │  low confidence: refusal  │
                          └─────────────┬─────────────┘
                                        │
                                        ▼
                          ┌───────────────────────────┐
                          │   Answer + cited sources  │
                          └───────────────────────────┘
```

All nodes read from and write to one shared state object (`app/state.py`). The graph wiring lives only in `app/graph.py`. Each node file knows nothing about its neighbours.

---

## How a question is answered

### 1. Query classification

`app/nodes/classify_query.py`

An LLM (Groq, `openai/gpt-oss-120b`, temperature 0) classifies the question with **structured output**: a Pydantic model (`app/schemas.py`) that returns a `query_type` plus a one-sentence `reasoning`.

| Type | Meaning | Route |
|---|---|---|
| `specific_ref` | Names a specific section, contact, defined term or table answerable from one place | `retrieve_direct` |
| `conceptual` | Asks to explain, summarise or compare an idea | `retrieve_hyde` → `retrieve_direct` |
| `multi_hop` | Needs information from several sections or documents | `retrieve_multihop` |

The prompt includes an explicit rule against a common mistake: a question can *sound* concrete without naming a specific entity. Such questions are `multi_hop` if answering them takes several sections.

### 2. Retrieval

#### Direct (hybrid) retrieval: `specific_ref` and `conceptual`

`app/nodes/retrieve_direct.py`

```text
                   ┌───────────────────────────┐
                   │       User question       │
                   └─────────────┬─────────────┘
                                 │
                                 ▼
                   ┌───────────────────────────┐
                   │       rewrite_query       │
                   │   LLM rewords it in the   │
                   │    documents' own terms   │
                   └─────────────┬─────────────┘
                                 │
                                 ▼
                   ┌───────────────────────────┐
                   │        search_query       │
                   └─────────────┬─────────────┘
                                 │
                 ┌───────────────┴───────────────┐
                 ▼                               ▼
   ┌───────────────────────────┐   ┌───────────────────────────┐
   │    BM25 keyword search    │   │   Dense search (Chroma)   │
   │      case-insensitive     │   │ MiniLM embeddings, top 10 │
   │           top 10          │   │    HyDE passage instead   │
   │                           │   │  for conceptual questions │
   └─────────────┬─────────────┘   └─────────────┬─────────────┘
                 │                               │
                 └───────────────┬───────────────┘
                                 ▼
                   ┌───────────────────────────┐
                   │   Reciprocal Rank Fusion  │
                   │     weights 0.5 / 0.5,    │
                   │     duplicates removed    │
                   └─────────────┬─────────────┘
                                 │
                                 ▼
                   ┌───────────────────────────┐
                   │      retrieved_chunks     │
                   └───────────────────────────┘
```

- **Query rewriting.** Users write casually ("without visiting a branch") but RBI documents use formal terms ("non-face-to-face", "video based customer identification process (V-CIP)"). An LLM rewrites the question into a search query in the documents' wording. It's told to keep every detail and never answer or add facts. The rewrite is used **only for searching and reranking**. The answer is still generated for the user's original question. If the rewrite fails (rate limit, network) or comes back empty, the original question is used.
- **BM25** finds exact terms, names and numbers. It uses a tokenizer (`bm25_tokenize` in `app/config.py`) that lowercases text and removes punctuation, so `"KYC?"`, `"KYC"` and `"kyc"` all match.
- **Dense search** finds text with the same meaning even when the words differ, using `sentence-transformers/all-MiniLM-L6-v2` embeddings stored in Chroma.
- **Reciprocal Rank Fusion** (`EnsembleRetriever`) merges the two ranked lists. A chunk ranked well by *both* methods comes first.

#### HyDE retrieval: `conceptual`

`app/nodes/retrieve_hyde.py`

A short question like *"Explain HCIN's approach to fair treatment"* doesn't sit close to a real policy paragraph in embedding space. **HyDE (Hypothetical Document Embeddings)** first asks the LLM to write a short, confident passage that *would* answer the question, in the style of an RBI circular or a lender's policy document. That passage is then used for the **dense** search.

The passage is invented, so it's **never** used for BM25 keyword matching or for the answer. BM25 still searches with the rewritten user question.

#### Multi-hop retrieval: `multi_hop`

`app/nodes/retrieve_multihop.py`

```text
                ┌───────────────────────────────────────┐
                │           Compound question           │
                └───────────────────┬───────────────────┘
                                    │
                                    ▼
                ┌───────────────────────────────────────┐
                │         LLM splits it into 2-4        │
                │      self-contained sub-questions     │
                └───────────────────┬───────────────────┘
                                    │
            ┌───────────────────────┼───────────────────────┐
            ▼                       ▼                       ▼
  ┌───────────────────┐   ┌───────────────────┐   ┌───────────────────┐
  │   Sub-question 1  │   │   Sub-question 2  │   │   Sub-question N  │
  │  hybrid retrieval │   │  hybrid retrieval │   │  hybrid retrieval │
  │  + rerank, top 5  │   │  + rerank, top 5  │   │  + rerank, top 5  │
  └─────────┬─────────┘   └─────────┬─────────┘   └─────────┬─────────┘
            │                       │                       │
            └───────────────────────┼───────────────────────┘
                                    ▼
                ┌───────────────────────────────────────┐
                │       record each sub-question's      │
                │               best score              │
                └───────────────────┬───────────────────┘
                                    │
                                    ▼
                ┌───────────────────────────────────────┐
                │    merge: drop duplicates, keep the   │
                │       best score, sort, cap at 6      │
                └───────────────────┬───────────────────┘
                                    │
                                    ▼
                ┌───────────────────────────────────────┐
                │ reranked_chunks + subquery_top_scores │
                └───────────────────────────────────────┘
```

- Each sub-question is **reranked against its own wording before merging**. If the combined pool were reranked against the original compound question, one sub-topic could crowd out the other and silently drop half the answer.
- Chunks returned by several sub-questions are **de-duplicated** by `(source_file, chunk_id)`. The LLM then never sees the same text twice under different citation numbers.
- The merged context is **capped** (`MULTIHOP_MAX_CHUNKS`) to keep it focused.
- The **best score of each sub-question** is kept separately for the confidence gate. It's recorded before de-duplication, so a chunk shared by two sub-questions counts for both.

### 3. Reranking

`app/nodes/rerank.py`

A cross-encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`) reads each `(query, chunk)` pair together and scores how relevant the chunk is. That's more accurate than comparing embeddings, but too slow to run over the whole corpus, so it only reranks the candidates retrieval found.

- For direct and HyDE questions, chunks are scored against the **rewritten search query**, the same wording they were retrieved with.
- Raw scores are passed through a **sigmoid** to map them to 0 to 1. The **top 5** (`RERANK_TOP_K`) are kept.
- Multi-hop chunks were already reranked per sub-question, so this node skips them.

The sigmoid scores are relevance signals, not calibrated probabilities.

### 4. Confidence gate

`app/nodes/confidence_gate.py`

Before any answer is written, the gate checks whether retrieval found anything genuinely relevant. For a policy assistant, a confident wrong answer about KYC or penal charges is worse than no answer.

```text
                  ┌───────────────────────────┐
                  │      After reranking      │
                  └─────────────┬─────────────┘
                                │
                ┌───────────────┴───────────────┐
                │ specific_ref /                │ multi_hop
                │ conceptual                    │
                ▼                               ▼
 ┌─────────────────────────────┐ ┌─────────────────────────────┐
 │         confidence =        │ │   confidence = average of   │
 │     best reranked score     │ │  sub-questions' best scores │
 │        pass if >= 0.4       │ │       pass if >= 0.25       │
 └──────────────┬──────────────┘ └──────────────┬──────────────┘
                │                               │
                └───────────────┬───────────────┘
                                │
                ┌───────────────┴───────────────┐
                │ pass                          │ fail
                ▼                               ▼
 ┌─────────────────────────────┐ ┌─────────────────────────────┐
 │           generate          │ │           abstain           │
 └─────────────────────────────┘ └─────────────────────────────┘
```

- Multi-hop uses its own, **lower** threshold. Its sub-questions are written by the LLM and usually match the documents less sharply than a user's direct question, and averaging pulls the score down further.
- Both thresholds were **calibrated on real scores** with `tests/calibrate_confidence.py`. It prints scores for questions the corpus answers and for off-topic ones, then suggests a value between them.
- If no scores exist at all, the gate abstains.

For multi-hop, the confidence is:

$$C_{\text{multi-hop}} = \frac{1}{n}\sum_{i=1}^{n} s_i$$

where $s_i$ is the best reranking score for sub-question $i$, and $n$ is the number of sub-questions.

### 5. Generation

`app/nodes/generate.py`

The LLM receives the top chunks as a numbered context block, for example `[1] (Source: Fair-Practice-Code-English.pdf, Page: 4)`. It's instructed to:

- answer **only** from that context, even when something is "common knowledge";
- **never** fill in details the context doesn't state, such as contact channels, authorities, time limits, amounts or process steps;
- answer the covered part and say plainly what the documents don't cover, instead of padding;
- cite every claim as `[1]` or `[1][3]`, and end with a `Sources: [...]` line.

After generation:

- Any `【1†L1-L4】`-style citations the model sometimes produces are rewritten to `[1]`.
- **Only the sources the answer actually cites** are kept. If the model cited nothing valid, all sources are kept, so the list is never empty.
- Page numbers are converted from the PDF loader's 0-based index to the 1-based page a PDF viewer shows.

### 6. Grounding check

`app/nodes/grounding_check.py`

A **separate** LLM call acts as a strict fact-checker. It compares the answer with the same context, so the generator isn't marking its own homework. It returns structured output: `grounded: bool` plus a list of `unsupported_claims`, which is printed to the console for debugging.

The pipeline records an explicit `path` in the state:

| `path` | Meaning |
|---|---|
| `generated` | Answer passed the fact-check |
| `abstained_low_confidence` | Confidence gate refused, so no answer was generated |
| `abstained_ungrounded` | An answer was generated but failed the fact-check |

### 7. Response formatting

`app/nodes/format_response.py`

| Path | What the user sees |
|---|---|
| `generated` | The answer, with its cited sources |
| `abstained_low_confidence` | *"I couldn't find a confident answer to this in the available policy documents…"* |
| `abstained_ungrounded` | *"I found related policy text, but I couldn't verify every part of the answer… so I'm not showing it."* Sources are cleared too, so the refusal doesn't look document-backed. |

---

## Ingestion: building the indexes

`app/ingestion/` is a one-off offline step. Run it whenever the PDFs change.

```text
              ┌───────────────────────────────┐
              │  Source PDFs (data/raw_pdfs/) │
              └───────────────┬───────────────┘
                              │
                              ▼
              ┌───────────────────────────────┐
              │           Load PDFs           │
              │     one document per page     │
              │       + source file name      │
              └───────────────┬───────────────┘
                              │
                              ▼
              ┌───────────────────────────────┐
              │       Split into chunks       │
              │    1000 chars, 150 overlap    │
              │           + chunk id          │
              └───────────────┬───────────────┘
                              │
                              ▼
              ┌───────────────────────────────┐
              │         Build indexes         │
              └───────────────┬───────────────┘
                              │
              ┌───────────────┴───────────────┐
              ▼                               ▼
┌───────────────────────────┐   ┌───────────────────────────┐
│        Wipe the old       │   │         BM25 index        │
│        Chroma index       │   │ case-insensitive tokenizer│
└─────────────┬─────────────┘   └─────────────┬─────────────┘
              │                               │
              ▼                               ▼
┌───────────────────────────┐   ┌───────────────────────────┐
│     Embed with MiniLM     │   │        BM25 pickle        │
│      stable chunk ids     │   └───────────────────────────┘
└─────────────┬─────────────┘
              │
              ▼
┌───────────────────────────┐
│        Chroma index       │
└───────────────────────────┘
```

- **No duplicate chunks.** The old Chroma index is deleted before every rebuild, and each chunk gets a stable id (`source_file:chunk_id`). Rebuilding can therefore never append a second copy of the corpus.
- **The BM25 tokenizer lives in `app/config.py`**, an importable module, not in the build script. Pickle stores functions by module path, so a tokenizer defined in a script run with `python -m` would be saved as `__main__.…` and fail to load in the API.
- At runtime, the retrieval nodes only **load** these indexes. Nothing is re-embedded per query.

---

## Backend API and web UI

```text
 ┌─────────────────────────────────┐
 │         Web UI (ui/web)         │
 │      user types a question      │
 └────────────────┬────────────────┘
                  │  POST /ask {"query": "..."}
                  ▼
 ┌─────────────────────────────────┐
 │     FastAPI (backend/api.py)    │
 └────────────────┬────────────────┘
                  │  ask_with_sources(query)
                  ▼
 ┌─────────────────────────────────┐
 │     RAG pipeline (LangGraph)    │
 └────────────────┬────────────────┘
                  │  JSON {answer, citations}
                  ▼
 ┌─────────────────────────────────┐
 │              Web UI             │
 │ renders the answer as sanitised │
 │   Markdown, groups sources by   │
 │           file + page           │
 └─────────────────────────────────┘
```

**API**: `backend/api.py`

```http
POST /ask
Content-Type: application/json

{ "query": "What does the KYC Master Direction say about V-CIP?" }
```

```json
{
  "answer": "V-CIP must ... [1][3]\n\nSources: [1][3]",
  "citations": [
    { "id": 1, "source_file": "RBI Official KYC Master Direction.pdf", "page": 29 },
    { "id": 3, "source_file": "RBI Official KYC Master Direction.pdf", "page": 30 }
  ]
}
```

**Web UI**: `ui/web/` (plain HTML, CSS and JavaScript)

- Sends the question to `http://127.0.0.1:8000/ask`.
- Renders the answer's Markdown (bullets, bold) with **marked**. It then sanitises the HTML with **DOMPurify**, so text from a PDF or the LLM can never run code in the browser. If the libraries can't load, it falls back to plain text.
- Shows a collapsible **Sources** list grouped by file and page, with the citation numbers each page supports, for example `[1][3] RBI Official KYC Master Direction.pdf — Page 29`.

---

## Document corpus

12 PDFs in `data/raw_pdfs/`, a mix of Home Credit India policies and RBI regulations:

| File | Document |
|---|---|
| `Fair-Practice-Code-English.pdf` | Fair Practices Code of Home Credit India Finance Pvt. Ltd. |
| `Grievance Redressal Policy_2020.pdf` | Grievance Redressal Policy of Home Credit India Finance Pvt. Ltd. |
| `RBI Official KYC Master Direction.pdf` | RBI Master Direction: Know Your Customer (KYC) Direction, 2016 (updated) |
| `Scale Based Regulation.pdf` | RBI (NBFC: Registration, Exemptions and Framework for Scale Based Regulation) Directions, 2025 |
| `36NT8C402BE7C2A349E0BFFF3C526668CD7A.pdf` | RBI (Digital Lending) Directions, 2025 |
| `125MD0601257105ED8375BB487AAA4C45F3B88AD0C5.pdf` | RBI Master Direction: Credit Information Reporting Directions, 2025 |
| `CIRCULARKFS1504242AE2500BAF494C2A82442B0B642705C1.pdf` | RBI circular: Key Facts Statement (KFS) for Loans & Advances |
| `FAIRLENDINGPRACTICE.pdf` | RBI circular: Fair Lending Practice: Penal Charges in Loan Accounts |
| `NOTI60936A9DFA85554DD1BF77BCF4611AA69D.pdf` | RBI circular: Responsible Lending Conduct: Release of Property Documents |
| `NT1085404663A577943BBB344A37057621C17.pdf` | RBI circular: Outsourcing of Financial Services: Recovery Agents |
| `ENT87_09112017.pdf` | RBI Directions on Managing Risks and Code of Conduct in Outsourcing of Financial Services by NBFCs |
| `RBIOS01072026.pdf` | FAQs: Reserve Bank - Integrated Ombudsman Scheme (RB-IOS), 2026 |

---

## Tech stack

| Component | Choice |
|---|---|
| Orchestration | LangGraph (`StateGraph`) |
| LLM (classify, rewrite, HyDE, decompose, generate, fact-check) | Groq: `openai/gpt-oss-120b` |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (local, HuggingFace) |
| Vector store | Chroma (persisted locally) |
| Keyword search | BM25 (`rank_bm25`, pickled) with a case- and punctuation-insensitive tokenizer |
| Retrieval fusion | Reciprocal Rank Fusion (`EnsembleRetriever`) |
| Reranking | Cross-encoder `ms-marco-MiniLM-L-6-v2` |
| PDF parsing | `pypdf` via LangChain `PyPDFLoader` |
| Backend | FastAPI + Uvicorn |
| Frontend | HTML, CSS, vanilla JavaScript, marked + DOMPurify |
| Evaluation | RAGAS |
| Testing | pytest (mocked, no API key needed) + manual node scripts |

---

## Project structure

```
PolicyLense/
├── app/
│   ├── config.py              # every tunable constant + the BM25 tokenizer
│   ├── state.py               # GraphState: the shared contract between nodes
│   ├── schemas.py             # Pydantic model for query classification
│   ├── graph.py               # wires all nodes and edges into the LangGraph
│   ├── ingestion/
│   │   ├── loader.py          # PDFs -> page Documents
│   │   ├── chunker.py         # pages -> 1000-char chunks with chunk_id
│   │   └── build_vectorstore.py  # builds Chroma + BM25 indexes (one-off)
│   └── nodes/
│       ├── classify_query.py  # specific_ref / conceptual / multi_hop
│       ├── retrieve_hyde.py   # hypothetical answer passage
│       ├── retrieve_direct.py # query rewrite + hybrid BM25/dense retrieval
│       ├── retrieve_multihop.py  # decompose -> retrieve + rerank each -> merge
│       ├── rerank.py          # cross-encoder reranking
│       ├── confidence_gate.py # generate or abstain
│       ├── generate.py        # cited answer from context only
│       ├── grounding_check.py # LLM fact-check
│       └── format_response.py # final user-facing text
├── backend/
│   └── api.py                 # FastAPI: POST /ask
├── ui/web/
│   ├── index.html
│   ├── script.js              # calls the API, renders Markdown + sources
│   └── style.css
├── data/
│   ├── raw_pdfs/              # source documents
│   ├── chroma_db/             # dense index (generated)
│   └── bm25_index.pkl         # keyword index (generated)
├── tests/                     # pytest suite, node scripts, calibration
├── evals/
│   ├── golden_eval_set.py     # hand-written question / answer pairs
│   └── ragas_eval.py          # runs the pipeline and scores it with RAGAS
├── main.py                    # builds the graph; ask() / ask_with_sources()
└── requirements.txt
```

---

## Configuration

Every tunable value lives in `app/config.py`, so you never have to search through node files.

| Setting | Value | Purpose |
|---|---|---|
| `CLASSIFIER_MODEL` / `GENERATION_MODEL` / `HYDE_MODEL` | `openai/gpt-oss-120b` | Groq models |
| `CHUNK_SIZE` / `CHUNK_OVERLAP` | 1000 / 150 | Chunking |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Dense embeddings |
| `TOP_K_PER_RETRIEVER` | 10 | Candidates from BM25 and from dense search |
| `RERANK_TOP_K` | 5 | Chunks kept after reranking |
| `MULTIHOP_MAX_CHUNKS` | 6 | Cap on merged multi-hop context |
| `CONFIDENCE_THRESHOLD` | 0.4 | Gate for direct / HyDE questions |
| `MULTIHOP_CONFIDENCE_THRESHOLD` | 0.25 | Gate for multi-hop questions |
| `GENERATION_TEMPERATURE` | 0.1 | Keeps answers close to the context |

Secrets are read from a `.env` file (`GROQ_API_KEY`).

---

## Setup and running

**1. Install dependencies** (Python 3.12):

```bash
pip install -r requirements.txt
```

**2. Add your Groq API key.** Create a `.env` file in the project root (get a key at https://console.groq.com/keys):

```
GROQ_API_KEY=your_key_here
```

**3. Build the indexes.** The repo already includes built indexes, so this is only needed after adding or changing PDFs in `data/raw_pdfs/`:

```bash
python -m app.ingestion.build_vectorstore
```

**4a. Run the web app:**

```bash
uvicorn backend.api:app --reload
```

Then open `ui/web/index.html` in your browser.

**4b. Or run from the command line:**

```bash
python main.py
```

`main.py` runs three sample questions, one per query type.

---

## Testing

**Automated tests.** These are fast, fully mocked, and need no API key, models or indexes:

```bash
python -m pytest tests/test_rerank_nodes.py
```

They cover reranking order and score alignment, metadata not being changed, multi-hop node outputs, and every confidence-gate branch (direct and multi-hop, high, low and missing scores).

**Node scripts.** Each pipeline stage can be run on its own against the real models (needs `GROQ_API_KEY`):

```bash
python -m tests.test_classify_query
python -m tests.test_retrieve_hyde
python -m tests.test_retrieval
python -m tests.test_retrieve_multihop
python -m tests.test_rerank
python -m tests.test_confidence_gate
python -m tests.test_generate        # also checks cited-only sources
python -m tests.test_grounding_check # real answer passes, fabricated answer fails
```

**Threshold calibration.** Re-run this after adding PDFs or changing models:

```bash
python -m tests.calibrate_confidence
```

It prints top scores for questions the corpus answers and for off-topic ones, for both direct and multi-hop questions, and suggests thresholds between the two groups.

---

## Evaluation

`evals/golden_eval_set.py` holds hand-written question and answer pairs across all three query types. `evals/ragas_eval.py` runs the full pipeline on them and scores the results with RAGAS:

- **Faithfulness**: do the answer's claims trace back to the retrieved context?
- **Answer relevancy**: does the answer address the question asked?
- **Context precision**: how much of what was retrieved was actually useful?
- **Context recall**: did retrieval find everything needed?

```bash
python -m evals.ragas_eval
```

Results are saved to `evals/results/` (git-ignored).

---

## Design decisions and lessons learned

Real issues found and fixed while building PolicyLense:

| Problem | Cause | Fix |
|---|---|---|
| Dense search returned only 2-3 unique chunks out of 10 | Every rebuild appended another full copy to Chroma (3,642 vectors for 882 chunks) | Wipe the index before rebuilding, and use stable chunk ids |
| Citations pointed one page early | `PyPDFLoader` pages are 0-based | Show `page + 1` |
| HyDE found the wrong text | The prompt asked for "academic paper" prose for a banking-policy corpus, and the fake passage was also used for BM25 | Write the passage in RBI/policy style, and use it for dense search only |
| `"KYC?"` didn't match `"KYC"` | BM25 split text on spaces only | Lowercase, punctuation-free tokenizer |
| Multi-hop context had duplicates and up to 20 chunks | Sub-question results were concatenated | De-duplicate, keep the best score, sort, cap |
| Off-topic questions got answered | Confidence threshold 0.05 was effectively off | Calibrated thresholds, with a separate multi-hop threshold |
| Answers with unsupported claims were shown with a small warning | Formatter displayed them anyway | Refuse ungrounded answers and clear their sources |
| Answers invented "phone, email" or RBI-referral steps | The model filled gaps with general knowledge | Stricter prompt that names the details it must never invent, and allows partial answers |
| Sources listed chunks the answer never used | Every retrieved chunk was listed | Keep only chunks cited as `[n]` |
| Casual questions missed the right text | Users' words differ from the documents' formal terms | LLM query rewriting before retrieval |
| Every parallel multi-hop branch searched the last sub-question | Python late binding in a loop of lambdas | Retrieve each sub-question explicitly |

---

## Future improvements

- **Document filter.** When a question names a document ("according to the KYC Master Direction…", "ABC.pdf"), search only that document's chunks. Chroma already stores `source_file` for this.
- **Paragraph-number lookup.** Answer "What does paragraph 18 of the KYC Master Direction say?" by labelling chunks with their paragraph numbers at ingestion time.
- **Safer query rewriting.** Search with both the original and the rewritten question and merge the results, so an occasional bad rewrite can't push out good results.
- **Corpus freshness.** Some Home Credit policies (for example the 2020 Grievance Redressal Policy) predate newer RBI rules in the corpus (RB-IOS 2026). Answers are faithful to what is retrieved, so keeping documents current matters.
- **Conversation memory** for follow-up questions.

---

*PolicyLense can make mistakes. Always verify important information against the original policy documents.*
