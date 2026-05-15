import fitz  # PyMuPDF — package is `pymupdf`, imports as `fitz`
import chromadb
from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    CharacterTextSplitter,
    TokenTextSplitter,
)
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


def _build_splitter(config: dict):
    strategy = config.get("chunking_strategy", "recursive")
    chunk_size = config.get("chunk_size", 1000)
    chunk_overlap = config.get("chunk_overlap", 200)

    if strategy == "recursive":
        return RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    if strategy == "character":
        return CharacterTextSplitter(
            separator=config.get("chunk_separator", "\n\n"),
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    if strategy == "token":
        return TokenTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    raise ValueError(f"Unknown chunking strategy: '{strategy}'")


def load_and_index_pdf(
    pdf_bytes: bytes,
    embedding_model: str = "all-MiniLM-L6-v2",
    chunking_config: dict | None = None,
) -> Chroma:
    pdf_doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    raw_text = ""
    for page in pdf_doc:
        raw_text += page.get_text()
    pdf_doc.close()

    splitter = _build_splitter(chunking_config or {})
    chunks = [c for c in splitter.create_documents([raw_text]) if c.page_content.strip()]

    embeddings = HuggingFaceEmbeddings(model_name=embedding_model)
    ephemeral_client = chromadb.EphemeralClient()
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        client=ephemeral_client,
        collection_name="rag_collection",
    )
    return vector_store
