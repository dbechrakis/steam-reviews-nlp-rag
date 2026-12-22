"""Compare the deployed semantic search with keyword search and a hybrid on the 80-question benchmark.

    python scripts/compare_keyword_search.py

Every method hands 20 candidates to the same cross-encoder, which keeps five. The semantic candidates and their
reranked order are the stored ones of baseline-v1, so only the other two are computed. No setting was tuned: BM25
uses its usual constants and the hybrid is a reciprocal rank fusion with the usual constant of 60.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from steam_review_rag.artifacts import ensure_artifacts  # noqa: E402
from steam_review_rag.evaluation import retrieval_metrics  # noqa: E402
from steam_review_rag.keyword import BM25, reciprocal_rank_fusion  # noqa: E402
from steam_review_rag.retrieval import SteamReviewRAG  # noqa: E402

OUTPUT = ROOT / "outputs" / "evaluation" / "keyword-v1"
METHODS = ("semantic", "keyword", "hybrid")
METRICS = {"precision": "target_game_precision_at_5", "coverage": "target_game_coverage_at_5",
           "anchor_hit": "anchor_hit_at_5"}
CANDIDATES = 20


def summarise(rows: list[dict]) -> list[dict]:
    rng = np.random.default_rng(0)
    out = []
    for category in ("named_game", "game_topic", "comparison", "all"):
        chosen = [r for r in rows if category in ("all", r["category"])]
        draws = rng.integers(len(chosen), size=(5000, len(chosen)))
        for method in METHODS:
            item = {"category": category, "questions": len(chosen), "method": method}
            for name, metric in METRICS.items():
                values = [r[method][metric] for r in chosen if r[method][metric] is not None]
                item[name] = float(np.mean(values)) if values else None
            pool = [r[method]["anchor_in_pool"] for r in chosen if r[method]["anchor_in_pool"] is not None]
            item["anchor_in_pool"] = float(np.mean(pool)) if pool else None
            if method != "semantic":
                gap = np.array([r[method][METRICS["precision"]] - r["semantic"][METRICS["precision"]] for r in chosen])
                item["precision_gain_95ci"] = [float(v) for v in np.percentile(gap[draws].mean(axis=1), [2.5, 97.5])]
            out.append(item)
    return out


def main() -> None:
    ensure_artifacts(ROOT)
    benchmark = json.loads((ROOT / "evaluation" / "benchmark.json").read_text())
    stored = {r["query_id"]: r for r in json.loads(
        (ROOT / "outputs" / "evaluation" / "baseline-v1" / "per_query.json").read_text())}
    backend = SteamReviewRAG.load(ROOT)
    backend.config.update(benchmark["model_revisions"])
    corpus = backend.corpus.assign(raw_row_id=backend.corpus["raw_row_id"].astype(str))
    ids = corpus["raw_row_id"].tolist()
    by_id = corpus.set_index("raw_row_id", drop=False)
    bm25 = BM25(corpus["review"].tolist())

    rows = []
    for query in benchmark["queries"]:
        if query["category"] == "unsupported":
            continue
        semantic = [r["raw_row_id"] for r in stored[query["query_id"]]["rankings"]["bi_encoder"]]
        keyword = [ids[i] for i in bm25.search(query["question"], CANDIDATES)]
        pools = {"keyword": keyword, "hybrid": reciprocal_rank_fusion([semantic, keyword], CANDIDATES)}
        rankings = {"semantic": stored[query["query_id"]]["rankings"]["reranked"]}
        for method, pool in pools.items():
            ranked = backend.rerank_candidates(query["question"], by_id.loc[pool], CANDIDATES)
            rankings[method] = ranked[["raw_row_id", "game_name"]].to_dict("records")
        record = {k: query[k] for k in ("query_id", "split", "category", "question")}
        anchors = set(query["anchor_review_ids"])
        for method, ranking in rankings.items():
            record[method] = retrieval_metrics(query, ranking)
            found = {r["raw_row_id"] for r in ranking}
            record[method]["anchor_in_pool"] = int(bool(found & anchors)) if anchors else None
            record[method]["top_5"] = ranking[:5]
        rows.append(record)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "per_query.json").write_text(json.dumps(rows, indent=1) + "\n")
    summary = summarise(rows)
    (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    for item in summary:
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in item.items()})


if __name__ == "__main__":
    main()
