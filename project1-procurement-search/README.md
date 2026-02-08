# Project 1: Procurement Semantic Search

A multi-layered search application demonstrating Qdrant advanced features, RAG pipelines, and cognee knowledge graph integration.

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                          USER QUERY                                 │
│                  "Which vendors supply laptops?"                    │
└──────────────────────────┬──────────────────────────────────────────┘
                           │
         ┌─────────────────┴─────────────────┐
         │                                   │
         ▼                                   ▼
┌─────────────────────┐           ┌─────────────────────┐
│  VECTOR SEARCH      │           │  KNOWLEDGE GRAPH    │
│  (Qdrant)           │           │  (cognee)           │
│                     │           │                     │
│  • Prefetch+RRF     │           │  • Entity extraction│
│  • Discovery API    │           │  • Relationships    │
│  • Recommend API    │           │  • Graph traversal  │
│  • Group API        │           │  • Summaries        │
└──────────┬──────────┘           └──────────┬──────────┘
           │                                  │
           └──────────────┬───────────────────┘
                          ▼
                  ┌───────────────┐
                  │   RAG LAYER   │
                  │  (LLM + ctx)  │
                  └───────┬───────┘
                          ▼
                    FINAL ANSWER
```

## Where cognee Fits

### Without cognee (Traditional Vector Search)
```
Query → Embedding → Qdrant → Top-K Chunks → LLM → Answer
```
**Limitation:** Cannot understand entity relationships or traverse the knowledge graph.

### With cognee (Knowledge Graph + Vector Search)
```
Query → cognee Graph Search → Entities + Relationships + Chunks → LLM → Answer
```

**cognee adds:**
1. **Entity Extraction** — Identifies vendors, products, invoices, transactions
2. **Relationship Mapping** — Knows "Invoice → Vendor", "LineItem → Product"
3. **Graph Traversal** — Can follow relationships: "Which vendors → supply → laptops?"
4. **Shared Nodes** — Deduplicates entities (e.g., all "Vendor 5" references point to same node)
5. **Semantic Summaries** — Generates document-level summaries for context

## File Structure (Refactored)

```
project1-procurement-search/
├── app.py                  # FastAPI backend (API endpoints only)
├── static/
│   ├── index.html          # Main UI (separated from Python)
│   ├── styles.css          # All CSS styles
│   └── app.js              # All JavaScript logic
├── .env                    # Environment configuration
└── README.md               # This file
```

## API Endpoints

| Endpoint | Method | Purpose | Backend |
|----------|--------|---------|---------|
| `/search` | GET | Vector search with Prefetch+RRF Fusion | Qdrant |
| `/search/grouped` | GET | Faceted search grouped by `type` | Qdrant Group API |
| `/discover` | GET | Context-aware search (positive/negative examples) | Qdrant Discovery API |
| `/recommend` | GET | Find similar/dissimilar items | Qdrant Recommend API |
| `/filter` | GET | Filtered search by payload fields | Qdrant |
| `/ask` | GET | **RAG Q&A** with thinking blocks | Qdrant + LLM |
| `/cognee-search` | GET | **Knowledge graph search** | cognee |
| `/add-knowledge` | POST | Ingest new data into graph | cognee |
| `/collections` | GET | List Qdrant collections & stats | Qdrant |

## cognee Search Types

When you click the **"cognee Graph"** button, you can choose:

| Mode | What It Does |
|------|--------------|
| **INSIGHTS** | Graph-aware insights with relationship context |
| **CHUNKS** | Raw document chunks with entity metadata |
| **SUMMARIES** | Document summaries extracted by cognee |
| **RAG_COMPLETION** | Retrieval + LLM reasoning using graph context |
| **GRAPH_COMPLETION** | Deep graph traversal with multi-hop relationships |

## Workflow Comparison

### Traditional RAG (`/ask`)
1. **Embed query** → nomic-embed-text (768-dim)
2. **Retrieve chunks** → Qdrant Prefetch+RRF Fusion (top 5)
3. **Generate answer** → Distil Labs LLM with chunks as context

### cognee Graph Search (`/cognee-search`)
1. **Parse query** → Extract intent & entities
2. **Graph traversal** → Follow relationships in Kuzu graph DB
3. **Retrieve context** → Entities + relationships + summaries
4. **Vector fusion** → Combine graph nodes with vector similarity
5. **Return results** → Structured entities with relationship context

## Example Use Cases

### 1. Vector Search (Qdrant only)
**Query:** "laptop invoices"
**Result:** Top documents mentioning laptops (no entity understanding)

### 2. cognee Graph Search
**Query:** "Which vendors supply laptops?"
**Result:** 
- **Entities extracted:** `Product: Laptop`, `Vendor 3`, `Vendor 10`
- **Relationships:** `Vendor 3 → supplies → Laptop`, `Vendor 10 → supplies → Laptop`
- **Answer:** Structured list of vendors with relationship metadata

### 3. RAG Q&A
**Query:** "What is the total spent on monitors?"
**Pipeline:**
- **Step 1:** Embed query (30ms)
- **Step 2:** Retrieve top 5 invoice chunks (14ms)
- **Step 3:** LLM reads chunks and calculates total (14s)
- **Answer:** "$15,360.85 across 5 invoices"

## When to Use Each

| Scenario | Best Approach |
|----------|---------------|
| **Keyword search** | `/search` (Qdrant vector) |
| **Entity-based questions** | `/cognee-search` (graph) |
| **Calculations/aggregations** | `/ask` (RAG + LLM) |
| **Find similar items** | `/recommend` (Qdrant Recommend API) |
| **Faceted browsing** | `/search/grouped` (Qdrant Group API) |

## Running Locally

```bash
# 1. Install dependencies
uv sync

# 2. Configure environment
cp .env.example .env
# Edit .env with Qdrant credentials

# 3. Start server
uv run python app.py

# 4. Open browser
open http://localhost:7777
```

## Code Modularity

**Before refactor:** All HTML/CSS/JS was embedded in `app.py` (850+ lines, hard to read)

**After refactor:**
- `app.py` — **Only API endpoints** (clean Python backend)
- `static/index.html` — **UI structure**
- `static/styles.css` — **All styling** (easy to customize)
- `static/app.js` — **All interactivity** (easy to debug)

## Next Steps

1. **Explore cognee** → Try the "cognee Graph" button with entity questions
2. **Compare results** → Run same query through both `/search` and `/cognee-search`
3. **Add your data** → Use `/add-knowledge` POST endpoint to ingest new invoices
4. **Customize UI** → Edit `static/styles.css` for different themes

---

**Key Insight:** cognee excels at **entity-relationship questions** while Qdrant excels at **semantic similarity**. The best approach is to use both together based on query type!
