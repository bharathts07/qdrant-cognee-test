"""
Project 1: Procurement Semantic Search
FastAPI app with local nomic-embed-text embeddings + Qdrant advanced features:
- Prefetch + Fusion (RRF) — multi-stage retrieval pipeline
- Discovery API — context-aware search with positive/negative examples
- Recommend API — positive/negative point-based recommendations
- Group API — faceted results by type
- Payload-indexed filtering
"""

import os
import sys
import json
import time
from pathlib import Path
from contextlib import asynccontextmanager

import numpy as np
from dotenv import load_dotenv

# Load environment first
load_dotenv()

# Configure cognee to use local Ollama for BOTH embeddings and LLM BEFORE importing cognee
os.environ["ENV"] = "dev"

# Embedding settings for cognee (local Ollama) - REQUIRED
os.environ["EMBEDDING_PROVIDER"] = "ollama"
os.environ["EMBEDDING_MODEL"] = "nomic-embed-text:latest"
os.environ["EMBEDDING_ENDPOINT"] = "http://localhost:11434/api/embed"
os.environ["EMBEDDING_DIMENSIONS"] = "768"
os.environ["HUGGINGFACE_TOKENIZER"] = "nomic-ai/nomic-embed-text-v1.5"
os.environ["TRANSFORMERS_TRUST_REMOTE_CODE"] = "true"  # Auto-trust HuggingFace tokenizer code

# LLM settings - Point OpenAI client to Ollama's OpenAI-compatible endpoint
# This allows litellm to use Ollama as if it were OpenAI
os.environ["OPENAI_API_KEY"] = "ollama"  # Ollama ignores this, but litellm requires it
os.environ["OPENAI_API_BASE"] = "http://localhost:11434/v1"  # Ollama's OpenAI-compatible endpoint
os.environ["OPENAI_BASE_URL"] = "http://localhost:11434/v1"  # Alternative env var name
os.environ["LLM_PROVIDER"] = "openai"  # Tell cognee to use "openai" provider (but it goes to Ollama)
os.environ["LLM_MODEL"] = "openai/cognee-distillabs-model-gguf-quantized"  # Prefix with openai/ for litellm
os.environ["LLM_API_KEY"] = "ollama"

from fastapi import FastAPI, Query
from fastapi.responses import HTMLResponse, FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from qdrant_client import QdrantClient
from qdrant_client.models import (
    FieldCondition,
    Filter,
    MatchValue,
    PayloadSchemaType,
    Prefetch,
    Fusion,
    FusionQuery,
    DiscoverQuery,
    DiscoverInput,
    ContextPair,
    RecommendQuery,
    RecommendInput,
    RecommendStrategy,
)

# Add shared module to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from shared.llm import init_llm, get_llm_response, get_model_name, is_available as llm_available, stream_llm_response
from shared.embeddings import init_embeddings, get_embedding

EMBED_MODEL_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "models",
    "nomic-embed-text",
    "nomic-embed-text-v1.5.f16.gguf",
)

qdrant = QdrantClient(
    url=os.environ["QDRANT_URL"],
    api_key=os.environ["QDRANT_API_KEY"],
)

LLM_MODEL_PATH = os.path.join(
    os.path.dirname(__file__), "..", "models", "cognee-distillabs-model-gguf-quantized", "model-quantized.gguf"
)
LLM_FALLBACK_PATH = os.path.join(
    os.path.dirname(__file__), "..", "models", "Qwen3-4B-Q4_K_M", "Qwen3-4B-Q4_K_M.gguf"
)

# cognee integration (optional, graceful fallback if not installed)
cognee_available = False
try:
    import cognee
    from cognee.api.v1.search import SearchType
    cognee_available = True
except ImportError:
    pass

COLLECTIONS = [
    "DocumentChunk_text",
    "Entity_name",
    "EntityType_name",
    "EdgeType_relationship_name",
    "TextDocument_name",
    "TextSummary_text",
]


def setup_payload_indexes():
    """Create payload indexes for fast filtering on key fields."""
    for collection in COLLECTIONS:
        try:
            qdrant.create_payload_index(
                collection_name=collection,
                field_name="type",
                field_schema=PayloadSchemaType.KEYWORD,
            )
        except Exception:
            pass
        try:
            qdrant.create_payload_index(
                collection_name=collection,
                field_name="text",
                field_schema=PayloadSchemaType.TEXT,
            )
        except Exception:
            pass


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_embeddings(EMBED_MODEL_PATH)
    init_llm([(LLM_MODEL_PATH, "Distil Labs"), (LLM_FALLBACK_PATH, "Qwen3-4B")])

    for c in COLLECTIONS:
        info = qdrant.get_collection(c)
        print(f"  {c}: {info.points_count} points")

    print("Setting up payload indexes...")
    setup_payload_indexes()

    if cognee_available:
        try:
            from cognee_community_vector_adapter_qdrant import register
            # NOTE: Not calling register() - cognee uses its imported LanceDB data
            # To use Qdrant instead, call register() but you'll need to re-run cognee.cognify()
            print("✓ cognee available (using LanceDB backend with imported data)")
        except ImportError:
            print("✓ cognee available (using default LanceDB backend)")
    else:
        print("cognee not installed. /cognee-search and /add-knowledge endpoints disabled.")

    print("Ready.")
    yield


app = FastAPI(title="Procurement Semantic Search", lifespan=lifespan)


@app.get("/")
async def index():
    """Redirect to chat interface."""
    from fastapi.responses import RedirectResponse
    return RedirectResponse(url="/chat")


@app.get("/chat", response_class=HTMLResponse)
async def chat_interface():
    """Serve the modern chat interface."""
    chat_path = Path(__file__).parent / "static" / "chat.html"
    with open(chat_path, 'r') as f:
        return f.read()


@app.get("/graph", response_class=HTMLResponse)
async def graph_visualization():
    """Serve the knowledge graph visualization interface."""
    graph_path = Path(__file__).parent / "static" / "graph.html"
    with open(graph_path, 'r') as f:
        return f.read()


@app.get("/api/graph-data")
async def get_graph_data():
    """
    Build knowledge graph from procurement data.
    Returns nodes (vendors + products) and edges (relationships).
    """
    import re
    
    # Fetch transaction summaries from Qdrant
    summaries = qdrant.scroll(
        collection_name="TextSummary_text",
        limit=500,
        with_payload=True
    )
    
    # Extract entities using pattern matching
    vendors = {}  # vendor_name -> count
    products = {}  # product_name -> count
    brands = {}  # brand_name -> count
    relationships = {}  # (vendor, product) -> weight
    brand_products = {}  # (brand, product) -> weight
    
    # Patterns based on actual data format
    # Vendors are referenced as "Vendor 7", "vendor #15", "vendor 20", etc.
    vendor_pattern = r'[Vv]endor\s*#?(\d+)'
    # Product types
    product_pattern = r'\b(monitor|laptop|SSD|RAM|keyboard|HDD|mouse|cable|switch|router|server|tablet|phone|printer|scanner|workstation|drive|adapter|NVMe)\b'
    # Brand names found in the data
    brand_pattern = r'\b(Team|AOC|WD Black|ViewSonic|Lenovo|Seagate|Toshiba|Ducky|Corsair|Samsung|Kingston|ASUS|Dell|HP|Logitech|Razer)\b'
    
    for point in summaries[0]:
        text = point.payload.get('text', '')
        
        # Find vendor IDs
        vendor_matches = re.findall(vendor_pattern, text)
        vendor_ids = [f"Vendor {v}" for v in vendor_matches]
        for v_id in vendor_ids:
            vendors[v_id] = vendors.get(v_id, 0) + 1
        
        # Find products
        product_matches = re.findall(product_pattern, text, re.IGNORECASE)
        for p in product_matches:
            product_name = p.upper() if p.upper() in ['SSD', 'HDD', 'RAM', 'NVME'] else p.title()
            products[product_name] = products.get(product_name, 0) + 1
        
        # Find brands
        brand_matches = re.findall(brand_pattern, text, re.IGNORECASE)
        for b in brand_matches:
            brand_name = b.title()
            brands[brand_name] = brands.get(brand_name, 0) + 1
        
        # Create vendor -> product relationships
        if vendor_ids and product_matches:
            for v in vendor_ids:
                for p in product_matches:
                    product_name = p.upper() if p.upper() in ['SSD', 'HDD', 'RAM', 'NVME'] else p.title()
                    key = (v, product_name)
                    relationships[key] = relationships.get(key, 0) + 1
        
        # Create brand -> product relationships
        if brand_matches and product_matches:
            for b in brand_matches:
                for p in product_matches:
                    product_name = p.upper() if p.upper() in ['SSD', 'HDD', 'RAM', 'NVME'] else p.title()
                    key = (b.title(), product_name)
                    brand_products[key] = brand_products.get(key, 0) + 1
    
    # Build nodes - include vendors, brands, and products
    nodes = []
    
    # Add vendor nodes
    for vendor, count in vendors.items():
        nodes.append({
            'id': f'vendor_{vendor.lower().replace(" ", "_")}',
            'label': vendor,
            'type': 'vendor',
            'group': 1,
            'size': min(12 + count * 0.5, 35),  # Scale node size by frequency
            'count': count
        })
    
    # Add brand nodes (as a different type for distinction)
    for brand, count in brands.items():
        nodes.append({
            'id': f'brand_{brand.lower().replace(" ", "_")}',
            'label': brand,
            'type': 'brand',
            'group': 3,
            'size': min(10 + count * 0.3, 25),
            'count': count
        })
    
    # Add product nodes
    for product, count in products.items():
        nodes.append({
            'id': f'product_{product.lower().replace(" ", "_")}',
            'label': product,
            'type': 'product',
            'group': 2,
            'size': min(8 + count * 0.1, 30),
            'count': count
        })
    
    # Build edges - vendor->product and brand->product
    edges = []
    
    # Vendor to product edges
    for (vendor, product), weight in relationships.items():
        edges.append({
            'source': f'vendor_{vendor.lower().replace(" ", "_")}',
            'target': f'product_{product.lower().replace(" ", "_")}',
            'weight': weight,
            'label': f'{weight} transaction{"s" if weight > 1 else ""}'
        })
    
    # Brand to product edges
    for (brand, product), weight in brand_products.items():
        edges.append({
            'source': f'brand_{brand.lower().replace(" ", "_")}',
            'target': f'product_{product.lower().replace(" ", "_")}',
            'weight': weight,
            'label': f'{weight} item{"s" if weight > 1 else ""}'
        })
    
    return {
        'nodes': nodes,
        'edges': edges,
        'stats': {
            'vendors': len(vendors),
            'products': len(products),
            'relationships': len(edges),
            'total_transactions': len(summaries[0])
        }
    }


# Mount static files directory (must be after route definitions to avoid conflicts)
STATIC_DIR = Path(__file__).parent / "static"
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# --- Chat & Graph Interface Endpoints ---


def classify_query(query: str) -> tuple[str, str, str]:
    """
    Classify query to route to best backend.
    Returns: (category, backend, reasoning)
    """
    prompt = f"""Classify this procurement query into ONE category:

Query: "{query}"

Categories:
- factual_lookup: Looking up specific documents, invoices, transactions, or data points
- relationship: Questions about connections between entities (vendors, products, categories)
- trend: Pattern analysis over time, spending trends, seasonal patterns
- aggregation: Calculations across multiple records (totals, averages, counts)

Return ONLY the category name (one word, lowercase)."""

    try:
        response = get_llm_response("You are a query classifier. Return only the category name.", prompt, max_tokens=20)
        category = response.strip().lower()
        valid_categories = ["factual_lookup", "relationship", "trend", "aggregation"]
        
        for cat in valid_categories:
            if cat in category:
                category = cat
                break
        else:
            category = "factual_lookup"
        
        # Determine backend and reasoning
        if category in ["relationship", "trend", "aggregation"]:
            backend = "cognee"
            reasoning = f"{category.replace('_', ' ').title()} queries work best with knowledge graph relationships"
        else:
            backend = "qdrant"
            reasoning = f"{category.replace('_', ' ').title()} queries work best with vector search and RAG"
        
        return category, backend, reasoning
    except:
        return "factual_lookup", "qdrant", "Fallback to vector search"


async def qdrant_rag_stream(query: str):
    """
    Stream Qdrant RAG pipeline with thinking blocks.
    Yields SSE events: thinking, chunks, token, done
    """
    import asyncio
    
    def sse_event(event_type: str, data: dict) -> str:
        return f"event: {event_type}\ndata: {json.dumps(data)}\n\n"
    
    # Step 1: Embedding
    yield sse_event("thinking", {"step": "embedding", "status": "running", "message": "Embedding query..."})
    t0 = time.time()
    await asyncio.sleep(0)  # Yield control
    vector = get_embedding(query)
    embed_ms = round((time.time() - t0) * 1000, 1)
    
    # Show vector preview for transparency
    vector_preview = f"[{', '.join([f'{v:.4f}' for v in vector[:8]])}...] (768 dimensions)"
    yield sse_event("thinking", {
        "step": "embedding", 
        "status": "complete", 
        "time_ms": embed_ms,
        "vector_preview": vector_preview,
        "message": f"Query embedded: {vector_preview}"
    })
    
    # Step 2: Retrieval with Prefetch + RRF
    yield sse_event("thinking", {"step": "retrieval", "status": "running", "message": "Searching vector database..."})
    t0 = time.time()
    await asyncio.sleep(0)
    
    results = qdrant.query_points(
        collection_name="DocumentChunk_text",
        prefetch=[
            Prefetch(query=vector, using="text", limit=50),
            Prefetch(query=vector, using="text", limit=20),
        ],
        query=FusionQuery(fusion=Fusion.RRF),
        limit=5,
        with_payload=True,
        with_vectors=True,  # Include vectors in response
    )
    
    chunks = []
    context_docs = []
    for p in results.points:
        payload = p.payload or {}
        text = payload.get("text", "")
        context_docs.append(text[:500])
        
        # Get the vector from the point if available
        chunk_vector = p.vector if hasattr(p, 'vector') and p.vector else None
        vector_preview = None
        if chunk_vector and isinstance(chunk_vector, (list, dict)):
            # Handle both list and named vector formats
            vec_data = chunk_vector.get('text', chunk_vector) if isinstance(chunk_vector, dict) else chunk_vector
            if vec_data and len(vec_data) > 0:
                vector_preview = f"[{', '.join([f'{v:.4f}' for v in vec_data[:8]])}...]"
        
        chunks.append({
            "id": str(p.id),
            "score": round(p.score, 3),
            "text": text[:200] + "..." if len(text) > 200 else text,
            "type": payload.get("type", "unknown"),
            "vector_preview": vector_preview,
        })
    
    retrieval_ms = round((time.time() - t0) * 1000, 1)
    yield sse_event("thinking", {
        "step": "retrieval",
        "status": "complete",
        "time_ms": retrieval_ms,
        "chunks_found": len(chunks)
    })
    yield sse_event("chunks", {"data": chunks})
    
    # Step 3: LLM Generation (streaming)
    yield sse_event("thinking", {"step": "generation", "status": "running", "message": "Generating answer..."})
    t0 = time.time()
    
    context = "\n---\n".join(context_docs)
    system_prompt = "You are a helpful procurement analyst. Answer questions concisely using the provided context."
    user_prompt = f"Context:\n{context}\n\nQuestion: {query}\n\nProvide a brief, direct answer:"
    
    try:
        for token in stream_llm_response(system_prompt, user_prompt, max_tokens=150):
            yield sse_event("token", {"text": token})
            await asyncio.sleep(0)
    except Exception as e:
        yield sse_event("token", {"text": f"[Error: {e}]"})
    
    llm_ms = round((time.time() - t0) * 1000, 1)
    yield sse_event("thinking", {"step": "generation", "status": "complete", "time_ms": llm_ms})
    yield sse_event("done", {"method": "qdrant_rag", "total_chunks": len(chunks)})


async def cognee_stream(query: str, search_type: str = "CHUNKS"):
    """
    Stream cognee search results with thinking blocks (raw data).
    """
    import asyncio
    
    def sse_event(event_type: str, data: dict) -> str:
        return f"event: {event_type}\ndata: {json.dumps(data)}\n\n"
    
    if not cognee_available:
        yield sse_event("error", {"message": "cognee not available"})
        yield sse_event("done", {"method": "cognee_error"})
        return
    
    # Step 1: Graph Search
    yield sse_event("thinking", {"step": "graph_search", "status": "running", "message": "Searching knowledge graph..."})
    t0 = time.time()
    await asyncio.sleep(0)
    
    try:
        st = getattr(SearchType, search_type.upper(), SearchType.CHUNKS)
        results = await cognee.search(query_text=query, query_type=st)
        items = [str(r)[:300] for r in results[:10]]
    except Exception as e:
        yield sse_event("error", {"message": f"cognee search failed: {e}"})
        yield sse_event("done", {"method": "cognee_error"})
        return
    
    search_ms = round((time.time() - t0) * 1000, 1)
    yield sse_event("thinking", {"step": "graph_search", "status": "complete", "time_ms": search_ms, "results_found": len(items)})
    
    # Step 2: Stream results as tokens
    yield sse_event("thinking", {"step": "formatting", "status": "running", "message": "Formatting results..."})
    
    formatted_response = f"Found {len(items)} results:\n\n"
    for i, item in enumerate(items, 1):
        formatted_response += f"{i}. {item}\n\n"
    
    # Stream the formatted response
    for chunk in [formatted_response[i:i+50] for i in range(0, len(formatted_response), 50)]:
        yield sse_event("token", {"text": chunk})
        await asyncio.sleep(0.01)
    
    yield sse_event("thinking", {"step": "formatting", "status": "complete", "time_ms": 10})
    yield sse_event("done", {"method": f"cognee_{search_type}", "total_results": len(items)})


async def cognee_stream_with_llm(query: str):
    """
    Stream cognee-style search using Qdrant collections populated by cognee export.
    Searches both Entity and TextSummary collections for graph-aware results.
    """
    import asyncio
    
    def sse_event(event_type: str, data: dict) -> str:
        return f"event: {event_type}\ndata: {json.dumps(data)}\n\n"
    
    # Step 1: Search cognee's knowledge graph data in Qdrant
    yield sse_event("thinking", {"step": "graph_search", "status": "running", "message": "Searching knowledge graph (entities + summaries)..."})
    t0 = time.time()
    await asyncio.sleep(0)
    
    try:
        # Embed query using our working embedding model
        query_vector = get_embedding(query)
        
        # For trend/aggregation queries, retrieve MORE data to enable proper analysis
        # Search TextSummary collection (invoice/transaction summaries) - get 30 for trends
        summary_results = qdrant.query_points(
            collection_name="TextSummary_text",
            query=query_vector,
            using="text",
            limit=30,  # More summaries for trend analysis
            with_payload=True,
            with_vectors=True,  # Include vectors for transparency
        )
        
        # Search Entity collection (vendors, products, SKUs, etc.)
        # Filter out IndexSchema metadata - we only want actual entities
        entity_filter = Filter(
            must_not=[
                FieldCondition(key="type", match=MatchValue(value="IndexSchema"))
            ]
        )
        
        entity_results = qdrant.query_points(
            collection_name="Entity_name",
            query=query_vector,
            using="text",
            query_filter=entity_filter,
            limit=20,  # Get more since we're filtering
            with_payload=True,
            with_vectors=True,  # Include vectors for transparency
        )
        
        # Combine results - prioritize summaries for trend queries
        context_items = []
        
        # Add top transaction/invoice summaries (for trend analysis)
        for p in summary_results.points[:20]:  # Use top 20 summaries
            text = p.payload.get("text", "")
            if text and len(str(text)) > 10:
                context_items.append(f"{str(text)[:400]}")
        
        # Add relevant entities (vendors, products)
        for p in entity_results.points[:5]:  # Top 5 entities
            text = p.payload.get("text", "")
            name = p.payload.get("name", "")
            if name and len(str(name)) > 2:
                context_items.append(f"Entity: {name}")
        
        if not context_items:
            raise ValueError("No results from knowledge graph search")
            
    except Exception as e:
        # Fallback to Qdrant RAG on error
        yield sse_event("thinking", {"step": "fallback", "status": "running", "message": f"Knowledge graph search error, using standard RAG..."})
        async for event in qdrant_rag_stream(query):
            yield event
        return
    
    search_ms = round((time.time() - t0) * 1000, 1)
    yield sse_event("thinking", {"step": "graph_search", "status": "complete", "time_ms": search_ms, "results_found": len(context_items)})
    
    # Show retrieved chunks for transparency - both summaries and entities
    chunks_preview = []
    
    # Add summaries
    for i, p in enumerate(summary_results.points[:8], 1):  # Top 8 summaries
        payload = p.payload or {}
        
        # Extract vector preview
        chunk_vector = p.vector if hasattr(p, 'vector') and p.vector else None
        vector_preview = None
        if chunk_vector and isinstance(chunk_vector, (list, dict)):
            vec_data = chunk_vector.get('text', chunk_vector) if isinstance(chunk_vector, dict) else chunk_vector
            if vec_data and len(vec_data) > 0:
                vector_preview = f"[{', '.join([f'{v:.4f}' for v in vec_data[:8]])}...]"
        
        chunks_preview.append({
            "id": str(p.id),
            "score": round(p.score, 3),
            "text": str(payload.get("text", ""))[:250],
            "type": "📄 Transaction Summary",
            "vector_preview": vector_preview,
        })
    
    # Add entities
    for i, p in enumerate(entity_results.points[:5], 1):  # Top 5 entities
        payload = p.payload or {}
        entity_name = payload.get("name", "")
        entity_type = payload.get("type", "Entity")
        text = payload.get("text", "")
        
        # Extract vector preview
        chunk_vector = p.vector if hasattr(p, 'vector') and p.vector else None
        vector_preview = None
        if chunk_vector and isinstance(chunk_vector, (list, dict)):
            vec_data = chunk_vector.get('text', chunk_vector) if isinstance(chunk_vector, dict) else chunk_vector
            if vec_data and len(vec_data) > 0:
                vector_preview = f"[{', '.join([f'{v:.4f}' for v in vec_data[:8]])}...]"
        
        if entity_name:
            display_text = f"{entity_name} ({entity_type})"
            if text:
                display_text += f" - {str(text)[:150]}"
            chunks_preview.append({
                "id": str(p.id),
                "score": round(p.score, 3),
                "text": display_text,
                "type": "🏢 Graph Entity",
                "vector_preview": vector_preview,
            })
    
    yield sse_event("chunks", {"data": chunks_preview})
    
    # Step 2: LLM Synthesis with explicit trend analysis instruction
    yield sse_event("thinking", {"step": "generation", "status": "running", "message": "Analyzing trends and aggregating data..."})
    t0 = time.time()
    
    context = "\n---\n".join(context_items)
    system_prompt = """You are a procurement data analyst. When asked about trends or aggregations:
1. AGGREGATE the data by vendor, product, or time period
2. Calculate TOTALS and identify PATTERNS
3. Present findings in a structured, comparative format
4. Include specific numbers and time periods when available"""
    
    user_prompt = f"""Transaction and invoice data from knowledge graph:

{context}

Question: {query}

Analyze the data above and provide:
- Aggregated totals by vendor
- Key trends or patterns
- Comparative insights
Be specific with numbers."""
    
    try:
        for token in stream_llm_response(system_prompt, user_prompt, max_tokens=250):
            yield sse_event("token", {"text": token})
            await asyncio.sleep(0)
    except Exception as e:
        yield sse_event("token", {"text": f"[Error: {e}]"})
    
    llm_ms = round((time.time() - t0) * 1000, 1)
    yield sse_event("thinking", {"step": "generation", "status": "complete", "time_ms": llm_ms})
    yield sse_event("done", {"method": "cognee_graph_rag", "total_results": len(context_items)})


@app.get("/chat-stream")
async def chat_stream(q: str = Query(...)):
    """
    Main chat endpoint with automatic routing and SSE streaming.
    Returns Server-Sent Events for real-time UI updates.
    """
    async def event_generator():
        def sse_event(event_type: str, data: dict) -> str:
            return f"event: {event_type}\ndata: {json.dumps(data)}\n\n"
        
        # Step 0: Classify query and show routing decision
        yield sse_event("thinking", {"step": "routing", "status": "running", "message": "Analyzing query type..."})
        t0 = time.time()
        category, backend, reasoning = classify_query(q)
        routing_ms = round((time.time() - t0) * 1000, 1)
        
        yield sse_event("thinking", {
            "step": "routing",
            "status": "complete",
            "time_ms": routing_ms,
            "category": category,
            "backend": backend,
            "reasoning": reasoning,
            "message": f"Routing to {backend.upper()}: {reasoning}"
        })
        
        # Send route indicator for UI badge
        yield sse_event("route", {"category": category, "backend": backend, "query": q})
        
        # Route to appropriate backend with fallback
        if backend == "cognee" and cognee_available:
            # Use cognee for graph-based queries (with automatic fallback)
            async for event in cognee_stream_with_llm(q):
                yield event
        else:
            # Use Qdrant RAG for factual lookups
            async for event in qdrant_rag_stream(q):
                yield event
    
    return StreamingResponse(event_generator(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7777)
