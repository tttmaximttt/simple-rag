"""Persistent settings chosen in the setup wizard, stored as JSON in DATA_DIR."""
import json
import os
import threading
from pathlib import Path

DATA_DIR = Path(os.environ.get("DATA_DIR", "./data"))
DATA_DIR.mkdir(parents=True, exist_ok=True)
CONFIG_PATH = DATA_DIR / "config.json"
UPLOAD_DIR = DATA_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

DEFAULTS = {
    "configured": False,
    "vector_store": {
        "type": "pgvector",  # pgvector | qdrant | chroma
        "pgvector": {"dsn": "postgresql://rag:rag@postgres:5432/rag"},
        "qdrant": {"url": "http://qdrant:6333", "api_key": ""},
        "chroma": {"path": str(DATA_DIR / "chroma")},
        "collection": "documents",
    },
    "embeddings": {
        "provider": "local",  # local | openai | ollama
        "local": {"model": "BAAI/bge-small-en-v1.5"},
        "openai": {"api_key": "", "model": "text-embedding-3-small", "base_url": "https://api.openai.com/v1"},
        "ollama": {"url": "http://ollama:11434", "model": "nomic-embed-text"},
    },
    "llm": {
        "provider": "anthropic",  # anthropic | openai | ollama
        "anthropic": {"api_key": "", "model": "claude-sonnet-5-5"},
        "openai": {"api_key": "", "model": "gpt-6-luna", "base_url": "https://api.openai.com/v1"},
        "ollama": {"url": "http://ollama:11434", "model": "llama3.1"},
        "temperature": 0.2,
    },
    # A cross-encoder that re-scores the top_n fused candidates against the question before the final top_k.
    "reranker": {
        "provider": "off",  # off | local | api
        "top_n": 30,
        "local": {"model": "BAAI/bge-reranker-v2-m3-int8", "device": "cpu"},  # device: cpu | cuda
        "api": {"base_url": "https://api.cohere.com/v2", "api_key": "", "model": "rerank-v3.5"},
    },
    # query_rewrite: have the LLM turn each question into search queries in the documents' languages. Off by
    # default: on the eval set it doesn't change Recall@1 and adds an LLM call to every search (README, Results).
    # search_mode: "vector", or "hybrid" to also search by keyword and fuse the two rankings.
    "rag": {"chunk_tokens": 400, "chunk_overlap_tokens": 60, "top_k": 5, "query_rewrite": False,
            "search_mode": "hybrid"},
}

SECRET_KEYS = {"api_key", "dsn"}
ADDRESS_KEYS = ("url", "base_url")  # where a secret beside them is sent
MASK = "********"
_LABELS = {"api_key": "API key", "dsn": "connection string", "url": "URL", "base_url": "base URL"}
_lock = threading.Lock()


def _merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for k, v in override.items():
        out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


# The retrieval defaults before hybrid search and no rewrite became the defaults. A config saved by an older
# version may not have these keys, and it was set up with these values, so they fill in what it doesn't have.
LEGACY_RAG = {"search_mode": "vector", "query_rewrite": True}


def load() -> dict:
    if CONFIG_PATH.exists():
        saved = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        if saved.get("configured"):
            saved = _merge({"rag": LEGACY_RAG}, saved)
        return _merge(DEFAULTS, saved)
    return _merge(DEFAULTS, {})


def save(cfg: dict) -> None:
    with _lock:
        tmp = CONFIG_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        os.chmod(tmp, 0o600)
        tmp.replace(CONFIG_PATH)


def redact(cfg):
    """Copy of the config safe to send to the browser: secrets are masked."""
    if isinstance(cfg, dict):
        return {k: (MASK if k in SECRET_KEYS and v else redact(v)) for k, v in cfg.items()}
    return cfg


class SecretNeeded(ValueError):
    pass


def unredact(new, old):
    """Put stored secrets back where the browser sent the mask."""
    if isinstance(new, dict) and isinstance(old, dict):
        return {k: (old.get(k) if k in SECRET_KEYS and v == MASK else unredact(v, old.get(k)))
                for k, v in new.items()}
    return new


def apply(body: dict, old: dict) -> dict:
    """The saved settings with the browser's changes applied. A saved secret is never kept beside a changed
    url/base_url, whether the mask was sent or the field left out: it would go to the new host."""
    merged = _merge(old, unredact(body, old))
    _check_secrets(body, old, merged)
    return merged


def _check_secrets(body, old, merged):
    if not (isinstance(merged, dict) and isinstance(old, dict)):
        return
    body = body if isinstance(body, dict) else {}
    moved = [k for k in ADDRESS_KEYS if merged.get(k) != old.get(k)]
    for k in SECRET_KEYS & merged.keys():
        typed = k in body and body[k] != MASK
        if moved and merged[k] and not typed:
            raise SecretNeeded(f"Enter the {_LABELS[k]} again: the {_LABELS[moved[0]]} changed")
    for k, v in merged.items():
        _check_secrets(body.get(k), old.get(k), v)
