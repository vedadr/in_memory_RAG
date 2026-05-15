import streamlit as st
from rag.ingest import load_and_index_pdf
from rag.graph import build_rag_graph
from rag.llm import build_llm
from rag.config import load_settings

SUGGESTED_PROMPTS = [
    "Give me a quick summary of the document",
    "What is this document about?",
    "What are the main chapters or sections?",
    "What are the key takeaways?",
    "List the most important topics covered",
    "What conclusions does the document reach?",
]

# ── Session state init ────────────────────────────────────────────────────────
for key, default in [
    ("vector_store", None),
    ("rag_graph", None),
    ("chat_history", []),
    ("pdf_processed", False),
    ("pending_input", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default

if "settings" not in st.session_state:
    st.session_state.settings = load_settings()

# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("Document RAG")

    cfg = st.session_state.settings
    provider = cfg["llm_provider"]
    model = cfg["ollama_model"] if provider == "ollama" else cfg["anthropic_model"]
    st.caption(f"LLM: {provider} / {model}")
    st.caption(f"Embeddings: {cfg['embedding_model']}")
    st.divider()

    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

    if st.button("Process PDF", disabled=uploaded_file is None):
        with st.spinner("Indexing document… (first run may download model weights)"):
            llm = build_llm(st.session_state.settings)
            pdf_bytes = uploaded_file.read()
            st.session_state.vector_store = load_and_index_pdf(
                pdf_bytes,
                embedding_model=st.session_state.settings["embedding_model"],
                chunking_config=st.session_state.settings,
            )
            st.session_state.rag_graph = build_rag_graph(
                st.session_state.vector_store, llm
            )
            st.session_state.chat_history = []
            st.session_state.pdf_processed = True
        st.success(f"Indexed: {uploaded_file.name}")

    if st.session_state.pdf_processed:
        st.caption("Document ready.")
        if st.button("Clear chat", use_container_width=True):
            st.session_state.chat_history = []
            st.session_state.pending_input = None
            st.rerun()

# ── Main area ─────────────────────────────────────────────────────────────────
st.title("Chat with your PDF")

if not st.session_state.pdf_processed:
    st.info("Upload a PDF in the sidebar and click **Process PDF** to get started.")

# Resolve input early — st.chat_input always renders at the page bottom visually
# regardless of where in the script it is called, so this doesn't affect layout.
user_input = st.chat_input(
    "Ask a question about the document…",
    disabled=not st.session_state.pdf_processed,
)
if user_input is None and st.session_state.pending_input:
    user_input = st.session_state.pending_input
    st.session_state.pending_input = None

# Suggested prompts — shown only when history is empty AND no input is incoming.
# Guarding on `not user_input` ensures the buttons are hidden on the same rerun
# that processes the suggestion, preventing a stale second-click.
if st.session_state.pdf_processed and not st.session_state.chat_history and not user_input:
    st.markdown("**Suggested questions**")
    cols = st.columns(2)
    for i, prompt in enumerate(SUGGESTED_PROMPTS):
        cols[i % 2].button(
            prompt,
            use_container_width=True,
            key=f"sugg_{i}",
            on_click=lambda p=prompt: st.session_state.__setattr__("pending_input", p),
        )

# Render chat history
for turn in st.session_state.chat_history:
    with st.chat_message("user"):
        st.write(turn["human"])
    with st.chat_message("assistant"):
        st.write(turn["ai"])
        if turn.get("sources"):
            with st.expander("Source chunks"):
                for i, chunk in enumerate(turn["sources"], 1):
                    st.markdown(f"**Chunk {i}**")
                    st.text(chunk.page_content[:500])

# Process input
if user_input:
    with st.chat_message("user"):
        st.write(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking…"):
            result = st.session_state.rag_graph.invoke({
                "question": user_input,
                "retrieved_docs": [],
                "answer": "",
                "chat_history": st.session_state.chat_history,
            })

        st.write(result["answer"])

        if result["retrieved_docs"]:
            with st.expander("Source chunks"):
                for i, doc in enumerate(result["retrieved_docs"], 1):
                    st.markdown(f"**Chunk {i}**")
                    st.text(doc.page_content[:500])

    st.session_state.chat_history.append({
        "human": user_input,
        "ai": result["answer"],
        "sources": result["retrieved_docs"],
    })
