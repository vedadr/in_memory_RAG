# In-Memory RAG Chatbot

A local RAG (Retrieval-Augmented Generation) chatbot built with LangGraph and Streamlit. Upload a PDF, ask questions about it, get answers grounded in the document.

Everything runs in-memory — no external database, no persistent storage. The vector store resets when the app restarts.

## Features

- PDF upload and automatic ingestion (chunking → embedding → ChromaDB in-memory)
- LangGraph agent with a retrieve → generate pipeline
- Suggested starter questions when a document is loaded
- Configurable LLM: Ollama (local, default) or Anthropic Claude
- Configurable embedding model (HuggingFace sentence-transformers, local)
- Configurable chunking strategy, chunk size, and overlap
- Settings persisted to `settings.json` between sessions
- Tailwind-inspired UI theme

## Stack

| Component | Library |
|-----------|---------|
| Orchestration | LangGraph |
| LLM | Ollama (default) / Anthropic Claude |
| Embeddings | HuggingFace `sentence-transformers` (local) |
| Vector store | ChromaDB (ephemeral / in-memory) |
| PDF parsing | PyMuPDF |
| Frontend | Streamlit |

## Requirements

- Python 3.14+
- [uv](https://docs.astral.sh/uv/) (or pip)
- [Ollama](https://ollama.com) installed and running (if using the default local LLM)

## Setup

**1. Clone and install dependencies**

```bash
git clone <repo-url>
cd APD2_in_memmory_RAG
uv pip install -e .
```

**2. Configure environment**

```bash
cp .env.example .env
```

Edit `.env` if needed. The defaults work out of the box with Ollama:

```env
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3.2
OLLAMA_BASE_URL=http://localhost:11434
```

To use Anthropic Claude instead:

```env
LLM_PROVIDER=anthropic
ANTHROPIC_API_KEY=sk-ant-...
ANTHROPIC_MODEL=claude-sonnet-4-6
```

**3. Pull an Ollama model** (if using Ollama)

```bash
ollama pull llama3.2
```

**4. Run the app**

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

## Usage

1. Upload a PDF using the sidebar file uploader
2. Click **Process PDF** — the document is chunked, embedded, and loaded into the in-memory vector store (first run downloads ~90 MB of embedding model weights)
3. Ask questions in the chat input, or click one of the suggested questions
4. Source chunks used to generate each answer are shown in an expandable section below the response
5. Use **Clear chat** in the sidebar to reset the conversation while keeping the document loaded

## Settings

Navigate to the **Settings** page (⚙️) to configure:

### Language Model
- **Provider**: Ollama (local) or Anthropic Claude
- **Ollama**: select from installed models detected via `ollama list`, or enter any model name manually
- **Anthropic**: select from known model IDs or enter a custom one

### Embedding Model
- Choose from popular HuggingFace sentence-transformer models or enter a custom model ID
- Models are downloaded on first use and cached at `~/.cache/huggingface/`
- Changing the embedding model requires re-processing the document

### Chunking Strategy
- **Recursive Character** (default) — splits on `\n\n`, `\n`, spaces, then characters; best for general text
- **Character** — splits on a single configurable separator
- **Token** — splits by token count; useful when your LLM has a strict context window
- **Chunk size**: 100–4000 (default 1000)
- **Chunk overlap**: 0–(chunk size − 100) (default 200)

Settings are saved to `settings.json` and applied on the next document processing.

## Project Structure

```
├── app.py                  # Streamlit entry point, navigation setup
├── pages/
│   ├── chat.py             # Chat UI with suggested prompts
│   └── settings.py         # LLM, embedding, and chunking settings
├── rag/
│   ├── config.py           # Settings load/save, Ollama model discovery
│   ├── graph.py            # LangGraph StateGraph (retrieve → generate)
│   ├── ingest.py           # PDF loading, chunking, embedding, ChromaDB indexing
│   ├── llm.py              # LLM factory (Ollama / Anthropic)
│   └── prompts.py          # System prompt for the generate node
├── .env.example            # Environment variable template
├── .streamlit/config.toml  # Tailwind UI theme
└── pyproject.toml          # Dependencies
```

## Notes

- The ChromaDB vector store is **ephemeral** — it lives in RAM and is lost when the app stops. Re-upload and re-process the document on each new session.
- `settings.json` stores your model and chunking preferences but never contains API keys (those stay in `.env`).
- The first document processing may be slow if the HuggingFace embedding model hasn't been downloaded yet.
