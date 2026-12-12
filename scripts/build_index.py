"""Build TF-IDF index and precompute/cache Sentence Transformer embeddings."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.assistant import HelpdeskAssistant


def main() -> int:
    assistant = HelpdeskAssistant(enable_semantic=True)
    print(f"Loaded KB: {len(assistant.kb)} entries (hash={assistant.kb.content_hash()[:12]})")
    print(f"TF-IDF index built in {assistant.tfidf.build_time_ms:.2f} ms ({len(assistant.tfidf.variants)} variants)")
    if assistant.semantic and assistant.semantic.is_available:
        print(
            f"Semantic model ready: {assistant.config.semantic_model_name} | "
            f"cache_hit={assistant.semantic.cache_hit} | "
            f"load={assistant.semantic.model_load_time_ms:.2f} ms | "
            f"embed={assistant.semantic.embedding_time_ms:.2f} ms"
        )
    else:
        err = assistant.semantic.load_error if assistant.semantic else "disabled"
        print(f"WARNING: Semantic model unavailable: {err}")
    print(f"Total cold start time: {assistant.cold_start_ms:.2f} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
