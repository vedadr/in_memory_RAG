import json
import subprocess
from pathlib import Path

_PROJECT_ROOT = Path(__file__).parent.parent
SETTINGS_FILE = _PROJECT_ROOT / "settings.json"

DEFAULTS: dict = {
    "llm_provider": "ollama",
    "ollama_model": "llama3.2",
    "ollama_base_url": "http://localhost:11434",
    "anthropic_model": "claude-sonnet-4-6",
    "embedding_model": "all-MiniLM-L6-v2",
    "chunking_strategy": "recursive",
    "chunk_size": 1000,
    "chunk_overlap": 200,
    "chunk_separator": "\n\n",
}

CHUNKING_STRATEGIES = {
    "recursive": "Recursive Character (recommended)",
    "character": "Character",
    "token": "Token",
}

KNOWN_ANTHROPIC_MODELS = [
    "claude-sonnet-4-6",
    "claude-opus-4-7",
    "claude-haiku-4-5-20251001",
]

KNOWN_EMBEDDING_MODELS = [
    "all-MiniLM-L6-v2",
    "all-mpnet-base-v2",
    "paraphrase-multilingual-MiniLM-L12-v2",
    "BAAI/bge-small-en-v1.5",
    "BAAI/bge-large-en-v1.5",
]


def load_settings() -> dict:
    if SETTINGS_FILE.exists():
        with open(SETTINGS_FILE) as f:
            return {**DEFAULTS, **json.load(f)}
    return DEFAULTS.copy()


def save_settings(settings: dict) -> None:
    with open(SETTINGS_FILE, "w") as f:
        json.dump(settings, f, indent=2)


def get_ollama_models() -> list[str]:
    """Return installed Ollama model names, or [] if Ollama is unreachable."""
    try:
        result = subprocess.run(
            ["ollama", "list"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode != 0:
            return []
        lines = result.stdout.strip().splitlines()
        return [line.split()[0] for line in lines[1:] if line.split()]
    except Exception:
        return []
