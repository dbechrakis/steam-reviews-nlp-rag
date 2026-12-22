"""The app and the API must serve the model revisions the benchmark measured. No models are loaded here."""

import json
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

from steam_review_rag.serving import load_serving_backend

ROOT = Path(__file__).resolve().parents[1]


class ServingTests(unittest.TestCase):
    def test_the_backend_gets_the_benchmarked_revisions(self):
        backend = types.SimpleNamespace(config={"embedding_model": "encoder", "reranker_model": "reranker"})
        retrieval = types.ModuleType("steam_review_rag.retrieval")
        retrieval.SteamReviewRAG = types.SimpleNamespace(load=lambda project_dir: backend)
        with mock.patch.dict(sys.modules, {"steam_review_rag.retrieval": retrieval}), \
                mock.patch("steam_review_rag.artifacts.ensure_artifacts") as verified:
            loaded = load_serving_backend(ROOT)
        verified.assert_called_once_with(ROOT)
        revisions = json.loads((ROOT / "evaluation" / "benchmark.json").read_text(encoding="utf-8"))["model_revisions"]
        self.assertEqual(set(revisions), {"embedding_revision", "reranker_revision"})
        for key, revision in revisions.items():
            self.assertEqual(loaded.config[key], revision)

    def test_the_app_and_the_api_have_no_loader_of_their_own(self):
        for name in ("app.py", "api.py"):
            source = (ROOT / "src" / "steam_review_rag" / name).read_text(encoding="utf-8")
            self.assertIn("load_serving_backend(", source, name)
            self.assertNotIn("SteamReviewRAG.load(", source, name)


if __name__ == "__main__":
    unittest.main()
