import streamlit as st
from rag.config import (
    load_settings,
    save_settings,
    get_ollama_models,
    KNOWN_ANTHROPIC_MODELS,
    KNOWN_EMBEDDING_MODELS,
    CHUNKING_STRATEGIES,
)

st.title("Settings")

if "settings" not in st.session_state:
    st.session_state.settings = load_settings()

cfg = st.session_state.settings.copy()

# ── LLM ──────────────────────────────────────────────────────────────────────
st.subheader("Language Model")

provider = st.radio(
    "Provider",
    options=["ollama", "anthropic"],
    index=0 if cfg["llm_provider"] == "ollama" else 1,
    format_func=lambda x: {"ollama": "Ollama (local)", "anthropic": "Anthropic Claude"}[x],
    horizontal=True,
)
cfg["llm_provider"] = provider

if provider == "ollama":
    cfg["ollama_base_url"] = st.text_input("Base URL", value=cfg["ollama_base_url"])

    installed = get_ollama_models()
    if installed:
        options = installed + ["Custom..."]
        default_idx = installed.index(cfg["ollama_model"]) if cfg["ollama_model"] in installed else len(installed)
        selected = st.selectbox("Installed models", options=options, index=default_idx)
    else:
        st.warning("Ollama not reachable — enter a model name manually.")
        selected = "Custom..."

    if selected == "Custom...":
        cfg["ollama_model"] = st.text_input(
            "Model name",
            value=cfg["ollama_model"],
            placeholder="e.g. llama3.2, mistral, phi4, gemma3",
        )
    else:
        cfg["ollama_model"] = selected

elif provider == "anthropic":
    st.info("API key is read from `ANTHROPIC_API_KEY` in your `.env` file.")
    options = KNOWN_ANTHROPIC_MODELS + ["Custom..."]
    default_idx = (
        KNOWN_ANTHROPIC_MODELS.index(cfg["anthropic_model"])
        if cfg["anthropic_model"] in KNOWN_ANTHROPIC_MODELS
        else len(KNOWN_ANTHROPIC_MODELS)
    )
    selected = st.selectbox("Model", options=options, index=default_idx)
    if selected == "Custom...":
        cfg["anthropic_model"] = st.text_input(
            "Model ID",
            value=cfg["anthropic_model"],
            placeholder="e.g. claude-opus-4-7",
        )
    else:
        cfg["anthropic_model"] = selected

# ── Embeddings ────────────────────────────────────────────────────────────────
st.subheader("Embedding Model")
st.caption("Changing this requires re-processing your document.")

emb_options = KNOWN_EMBEDDING_MODELS + ["Custom..."]
default_emb_idx = (
    KNOWN_EMBEDDING_MODELS.index(cfg["embedding_model"])
    if cfg["embedding_model"] in KNOWN_EMBEDDING_MODELS
    else len(KNOWN_EMBEDDING_MODELS)
)
selected_emb = st.selectbox("Model (HuggingFace)", options=emb_options, index=default_emb_idx)
if selected_emb == "Custom...":
    cfg["embedding_model"] = st.text_input(
        "HuggingFace model ID",
        value=cfg["embedding_model"],
        placeholder="e.g. BAAI/bge-m3, intfloat/e5-large-v2",
    )
else:
    cfg["embedding_model"] = selected_emb

# ── Chunking ─────────────────────────────────────────────────────────────────
st.subheader("Chunking Strategy")
st.caption("Changing these requires re-processing your document.")

strategy_labels = list(CHUNKING_STRATEGIES.keys())
strategy_idx = (
    strategy_labels.index(cfg["chunking_strategy"])
    if cfg["chunking_strategy"] in strategy_labels
    else 0
)
cfg["chunking_strategy"] = st.selectbox(
    "Strategy",
    options=strategy_labels,
    index=strategy_idx,
    format_func=lambda k: CHUNKING_STRATEGIES[k],
)

col1, col2 = st.columns(2)
cfg["chunk_size"] = col1.slider(
    "Chunk size",
    min_value=100,
    max_value=4000,
    value=cfg["chunk_size"],
    step=100,
    help="Maximum number of characters (or tokens for Token strategy) per chunk.",
)
max_overlap = cfg["chunk_size"] - 100
cfg["chunk_overlap"] = col2.slider(
    "Chunk overlap",
    min_value=0,
    max_value=max_overlap,
    value=min(cfg["chunk_overlap"], max_overlap),
    step=50,
    help="How many characters overlap between consecutive chunks.",
)

if cfg["chunking_strategy"] == "character":
    cfg["chunk_separator"] = st.text_input(
        "Separator",
        value=cfg.get("chunk_separator", "\n\n"),
        help="The string to split on. Use \\n\\n for paragraphs, \\n for lines.",
    )

# ── Save ──────────────────────────────────────────────────────────────────────
if st.button("Save settings", type="primary"):
    save_settings(cfg)
    st.session_state.settings = cfg
    # Invalidate chat state so everything is rebuilt with new config
    st.session_state.rag_graph = None
    st.session_state.vector_store = None
    st.session_state.pdf_processed = False
    st.session_state.chat_history = []
    st.success("Saved. Please re-process your document on the Chat page.")
