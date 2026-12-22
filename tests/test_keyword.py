import json
import unittest
from pathlib import Path

import numpy as np

from steam_review_rag.keyword import BM25, reciprocal_rank_fusion

ROOT = Path(__file__).resolve().parents[1]
TEXTS = ["the cat sat on the mat", "Portal 2 puzzles are great great great", "portal puzzles", "a long story about a dog and a cat"]


class KeywordTests(unittest.TestCase):
    def test_a_score_matches_the_formula(self):
        lengths = [6, 7, 2, 9]
        idf = np.log1p((4 - 1 + 0.5) / (1 + 0.5))
        expected = idf * 3 * 2.5 / (3 + 1.5 * (0.25 + 0.75 * 7 / np.mean(lengths)))
        np.testing.assert_allclose(BM25(TEXTS).scores("GREAT?"), [0, expected, 0, 0])

    def test_search_orders_by_score_and_skips_texts_without_a_shared_word(self):
        self.assertEqual(BM25(TEXTS).search("Portal 2 puzzles", 4), [1, 2])
        self.assertEqual(BM25(TEXTS).search("spaceship", 4), [])

    def test_fusion_prefers_what_both_rankings_find(self):
        self.assertEqual(reciprocal_rank_fusion([["a", "b", "c"], ["b", "d"]], 3), ["b", "a", "d"])

    def test_the_published_table_comes_from_the_stored_records(self):
        folder = ROOT / "outputs" / "evaluation" / "keyword-v1"
        rows = json.loads((folder / "per_query.json").read_text())
        summary = json.loads((folder / "summary.json").read_text())
        readme = (ROOT / "evaluation" / "README.md").read_text()
        self.assertEqual(len(rows), 70)
        for category in ("named_game", "game_topic", "comparison", "all"):
            chosen = [r for r in rows if category in ("all", r["category"])]
            cells = []
            for method in ("semantic", "keyword", "hybrid"):
                precision = np.mean([r[method]["target_game_precision_at_5"] for r in chosen])
                coverage = np.mean([r[method]["target_game_coverage_at_5"] for r in chosen])
                stored = next(x for x in summary if x["category"] == category and x["method"] == method)
                self.assertAlmostEqual(stored["precision"], precision)
                self.assertAlmostEqual(stored["coverage"], coverage)
                cells.append(f"{precision:.1%} / {coverage:.1%}")
            self.assertIn(f"({len(chosen)}) | " + " | ".join(cells) + " |", readme)


if __name__ == "__main__":
    unittest.main()
