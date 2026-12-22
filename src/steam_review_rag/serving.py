"""The one way the app and the API load the retrieval backend.

Model imports stay inside the function, so tests and tools can import this module without torch.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from steam_review_rag.retrieval import SteamReviewRAG


def load_serving_backend(project_dir: Path) -> SteamReviewRAG:
    """Verify the artifacts and load them with the model revisions the retrieval benchmark and its CI gate measured."""
    from steam_review_rag.artifacts import ensure_artifacts
    from steam_review_rag.retrieval import SteamReviewRAG

    benchmark = json.loads((project_dir / "evaluation" / "benchmark.json").read_text(encoding="utf-8"))
    ensure_artifacts(project_dir)
    backend = SteamReviewRAG.load(project_dir)
    backend.config.update(benchmark["model_revisions"])
    return backend
