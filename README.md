# Second Brain Agent

An AI-powered personal knowledge graph system that goes beyond traditional vector RAG by combining **graph-based retrieval**, **entity extraction**, and **agentic knowledge synthesis**.

## Architecture & UX Flow

### System Architecture

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                           Second Brain Agent                                 │
├─────────────────────────────────────────────────────────────────────────────┤
│                                                                              │
│  ┌──────────────┐     ┌──────────────┐     ┌──────────────┐                │
│  │   Markdown   │     │   YouTube    │     │   Future     │                │
│  │   Ingester   │     │   Ingester   │     │   Sources    │                │
│  └──────┬───────┘     └──────┬───────┘     └──────┬───────┘                │
│         │                    │                    │                         │
│         └────────────┬───────┴────────────────────┘                         │
│                      ▼                                                       │
│         ┌────────────────────────┐                                          │
│         │   Ingestion Pipeline   │                                          │
│         │  • Chunking (tiktoken) │                                          │
│         │  • Entity Extraction   │                                          │
│         └───────────┬────────────┘                                          │
│                     │                                                        │
│      ┌──────────────┴──────────────┐                                        │
│      ▼                             ▼                                        │
│  ┌────────────┐            ┌─────────────┐                                  │
│  │   Neo4j    │            │  ChromaDB   │                                  │
│  │  (Graph)   │            │  (Vectors)  │                                  │
│  │            │            │             │                                  │
│  │ Entities   │            │ Raw Chunks  │                                  │
│  │ Relations  │            │ Embeddings  │                                  │
│  └─────┬──────┘            └──────┬──────┘                                  │
│        │                          │                                         │
│        └────────────┬─────────────┘                                         │
│                     ▼                                                        │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                    LangGraph Query Pipeline                          │   │
│  │  ┌──────────┐   ┌──────────┐   ┌──────────┐   ┌──────────────┐     │   │
│  │  │ Extract  │──▶│  Graph   │──▶│  Vector  │──▶│  Synthesize  │     │   │
│  │  │ Entities │   │  Search  │   │  Search  │   │    Answer    │     │   │
│  │  └──────────┘   └──────────┘   └──────────┘   └──────────────┘     │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                                                              │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐             │
│  │  Gap Detector   │  │  Learning Path  │  │  Query Agent    │             │
│  │     Agent       │  │     Agent       │  │                 │             │
│  └─────────────────┘  └─────────────────┘  └─────────────────┘             │
│                                                                              │
├─────────────────────────────────────────────────────────────────────────────┤
│                     FastAPI Backend + Next.js Frontend                        │
└─────────────────────────────────────────────────────────────────────────────┘
```

### User Experience Flow

For detailed UX flow diagrams showing panel interactions, responsive design, and cross-panel navigation, see: **[docs/ux-flow-diagram.md](docs/ux-flow-diagram.md)**

Key UX features:
- **Live Stats Bar**: Real-time entity/relationship counts
- **Smart Navigation**: Click suggested topics to auto-navigate between panels
- **Progressive Disclosure**: Expandable sources and detailed information
- **Responsive Design**: Mobile-friendly layout with collapsible sidebar
- **Visual Feedback**: Loading states, success indicators, and error handling

## Quick Start

### 1. Prerequisites

- Python 3.11+
- Docker and Docker Compose
- OpenAI API key
- Node.js 18+ (for frontend)

### 2. Setup

```bash
# Clone and enter project
cd second-brain-agent

# Copy environment file and add your OpenAI API key
cp .env.example .env
# Edit .env and set OPENAI_API_KEY=your-key-here

# Start Neo4j
docker-compose up -d

# Install Python dependencies with uv
uv sync

# Or with pip
pip install -r requirements.txt

# Install frontend dependencies
cd frontend
npm install
cd ..

# Seed database with sample data
python seeds/seed_data.py
```

### 3. Start the Applications

**Option 1: Development Mode (Recommended)**
```bash
# Terminal 1: Start backend
python cli.py serve

# Terminal 2: Start frontend
cd frontend
npm run dev
```

**Option 2: Production Mode**
```bash
# Build and start frontend
cd frontend
npm run build
npm start

# Backend (in separate terminal)
python cli.py serve
```

### 4. Access the Applications

- **Frontend UI**: http://localhost:3000
- **Backend API**: http://localhost:8000
- **Neo4j Browser**: http://localhost:7474 (neo4j / secondbrain)

### 5. Verify Setup

```bash
# Check graph statistics via CLI
python cli.py graph-stats

# Or view in the frontend UI
# Open http://localhost:3000 and check the StatsBar
```

## Usage

### Web UI (Recommended)

The modern web interface provides the full experience with visual feedback:

1. **Chat Panel**: Query your knowledge graph with natural language
2. **Ingest Panel**: Add YouTube videos or markdown files
3. **Gaps Panel**: Discover knowledge gaps with priority filtering
4. **Learn Panel**: Generate structured learning paths

Access at **http://localhost:3000**

### CLI Commands

For scripting and automation, use the CLI:

```bash
# Ingest a markdown file
python cli.py ingest notes/kubernetes_resilience.md

# Ingest a YouTube video
python cli.py ingest --youtube "https://youtube.com/watch?v=xxx"

# Query your knowledge
python cli.py query "what do I know about resilience?"

# Find knowledge gaps
python cli.py gaps

# Generate a learning path
python cli.py learn "chaos engineering"

# Show graph statistics
python cli.py graph-stats

# Search for entities
python cli.py search "kubernetes"

# Start the API server
python cli.py serve
```

### API Endpoints

Start the server with `python cli.py serve` or `uvicorn backend.app.main:app --reload`

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/ingest` | POST | Ingest markdown or YouTube content |
| `/query` | POST | Query the knowledge graph |
| `/gaps` | GET | Detect knowledge gaps |
| `/learn` | POST | Generate learning path |
| `/stats` | GET | Get graph statistics |
| `/entities` | GET | List all entities |
| `/entities/{name}` | GET | Get entity details |
| `/search?q=term` | GET | Search entities |

#### Example API Calls

```bash
# Ingest a document
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"source_type": "markdown", "path_or_url": "notes/kubernetes_resilience.md"}'

# Query the knowledge graph
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "What do I know about resilience?"}'

# Get knowledge gaps
curl http://localhost:8000/gaps

# Generate learning path
curl -X POST http://localhost:8000/learn \
  -H "Content-Type: application/json" \
  -d '{"topic": "chaos engineering"}'
```

## Example Queries and Expected Output

### Query: "What do I know about resilience?"

```
Question: What do I know about resilience?

Answer:
Based on your knowledge graph, you have substantial knowledge about resilience,
particularly in the context of Kubernetes and distributed systems.

Key concepts you've captured:
- **Liveness Probes**: Health checks that tell Kubernetes if a container is alive
- **Readiness Probes**: Indicate whether a container is ready to receive traffic
- **Circuit Breakers**: Prevent cascade failures by stopping requests to failing services
- **PodDisruptionBudgets**: Protect applications during voluntary disruptions

Your notes emphasize that resilience requires a multi-layered approach combining
proper health checks, graceful degradation, and chaos engineering practices.

Sources: notes/kubernetes_resilience.md, https://youtube.com/watch?v=k8s_reliable_001
```

### Query: "How do AI agents use memory?"

```
Question: How do AI agents use memory?

Answer:
Your knowledge base covers several memory patterns for AI agents:

1. **Short-term memory**: Conversation history within the LLM context window
2. **Episodic memory**: Stores past interactions and outcomes (vector databases work well)
3. **Semantic memory**: Facts and relationships stored in knowledge graphs like Neo4j
4. **Procedural memory**: Remembers successful strategies and tool combinations

The key insight from your notes is that memory isn't just storage—it's an active
system that shapes how agents perceive and respond to new situations.

Sources: notes/ai_agents_overview.md, https://youtube.com/watch?v=ai_memory_002
```

## Graph RAG vs Vector RAG

### Traditional Vector RAG

Standard RAG systems embed documents into vectors and retrieve chunks based on semantic similarity. While effective for finding relevant passages, this approach has limitations:

- **Flat retrieval**: All chunks are treated equally, missing hierarchical relationships
- **Context isolation**: Each chunk is retrieved independently, losing connections between concepts
- **No reasoning over structure**: Can't answer questions like "what concepts connect X to Y?"

### Graph-Enhanced RAG (This Project)

This project combines vector similarity with knowledge graph traversal:

1. **Entity Extraction**: Uses GPT-4o-mini with structured outputs to extract entities (Concepts, Tools, Practices, etc.) and their relationships from every document
2. **Graph Storage**: Entities and relationships are stored in Neo4j, creating a web of connected knowledge
3. **Hybrid Retrieval**: Queries trigger both graph traversal (finding connected concepts) and vector search (finding relevant text)
4. **Synthesis**: The LLM receives both structural context (what's connected to what) and textual context (actual content)

This enables capabilities impossible with pure vector RAG:
- **Gap detection**: Find isolated concepts that should connect to others
- **Learning paths**: Traverse the graph to build ordered learning sequences
- **Relationship queries**: "How does X relate to Y?" uses actual graph paths
- **Knowledge synthesis**: Combine information from multiple connected sources

## Key AI Concepts Demonstrated

### 1. Structured Outputs for Entity Extraction
Uses OpenAI's structured output feature with Pydantic models to reliably extract entities and relationships—no regex parsing or prompt engineering hacks.

### 2. LangGraph State Machines
The query pipeline is implemented as a LangGraph StateGraph with explicit nodes (extract → search graph → search vectors → synthesize) and typed state. This makes agent behavior debuggable and predictable.

### 3. Multi-Store Architecture
Combines Neo4j (relationships) with ChromaDB (embeddings) to leverage the strengths of both. Graph for structure, vectors for semantic similarity.

### 4. Agentic Knowledge Management
Goes beyond passive retrieval to active knowledge management:
- Gap detector identifies what you *don't* know
- Learning path agent builds on what you *do* know
- Query agent synthesizes across multiple sources

## Project Structure

```
second-brain-agent/
├── backend/
│   ├── app/
│   │   └── main.py              # FastAPI application
│   ├── agents/
│   │   ├── extractor.py         # Entity + relationship extraction
│   │   ├── query_agent.py       # Graph traversal + synthesis
│   │   ├── gap_detector.py      # Knowledge gap detection
│   │   └── learning_path.py     # Learning path generation
│   ├── ingestion/
│   │   ├── markdown_ingester.py # Markdown file processing
│   │   ├── youtube_ingester.py  # YouTube transcript processing
│   │   └── pipeline.py          # Orchestrates full ingestion
│   ├── graph/
│   │   ├── neo4j_client.py      # Neo4j connection + CRUD
│   │   └── traversal.py         # Graph traversal logic
│   ├── rag/
│   │   └── vector_store.py      # ChromaDB setup
│   ├── config.py                # Settings management
│   └── models.py                # LLM client factory
├── frontend/                    # Next.js web application
│   ├── src/
│   │   ├── app/
│   │   │   ├── page.tsx         # Main chat/query UI
│   │   │   ├── layout.tsx       # App layout
│   │   │   └── globals.css     # Tailwind styles
│   │   ├── components/
│   │   │   ├── ChatPanel.tsx    # Main query interface
│   │   │   ├── IngestPanel.tsx  # Ingest markdown/youtube
│   │   │   ├── GapsPanel.tsx    # Knowledge gaps display
│   │   │   ├── LearnPanel.tsx   # Learning path display
│   │   │   ├── StatsBar.tsx     # Entity/relationship counts
│   │   │   └── SourceBadge.tsx  # Shows source URLs on answers
│   │   └── config.ts           # Backend URL config
│   ├── package.json
│   ├── tailwind.config.ts
│   └── tsconfig.json
├── notes/                       # Sample knowledge files
├── seeds/
│   └── seed_data.py             # Database seeding script
├── cli.py                       # Typer CLI
├── docker-compose.yml           # Neo4j container
├── pyproject.toml               # Project configuration
└── README.md
```

## Configuration

Environment variables (set in `.env`):

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | (required) | Your OpenAI API key |
| `NEO4J_URI` | `bolt://localhost:7687` | Neo4j connection URI |
| `NEO4J_USER` | `neo4j` | Neo4j username |
| `NEO4J_PASSWORD` | `secondbrain` | Neo4j password |
| `CHROMA_PERSIST_DIR` | `./state/chroma` | ChromaDB storage path |

## Development

```bash
# Run with auto-reload
python cli.py serve --reload

# Run tests
pytest

# Clear and reseed database
python seeds/seed_data.py --clear --force
```

## Troubleshooting

### Neo4j Connection Failed
```bash
# Check if Neo4j is running
docker-compose ps

# View Neo4j logs
docker-compose logs neo4j

# Restart Neo4j
docker-compose restart neo4j
```

### No Entities Extracted
- Ensure your OpenAI API key is set correctly
- Check that documents have substantial content (>50 characters per chunk)
- View extraction logs: set `LOG_LEVEL=DEBUG`

### Empty Query Results
- Run `python cli.py graph-stats` to verify data exists
- Try broader search terms
- Check Neo4j browser at http://localhost:7474

## License

MIT
