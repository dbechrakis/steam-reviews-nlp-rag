"""Judge the stored answers again with a model from another family and measure how often the two judges agree.

    python scripts/second_judge.py

The first judge, gpt-oss-20b, belongs to the same family as the generator. This reads the same answers, splits them
into the same claims, shows the second judge the same evidence and prompt, and compares the labels. The answers and
the first verdicts are not changed. A run that hits the provider's limit saves what it has, and the next run judges
only what is missing.
"""

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from evaluate_answers import (  # noqa: E402
    RateLimitExhausted,
    call_with_backoff,
    evidence_for,
)

from steam_review_rag import answer_eval as ae  # noqa: E402

FIRST = ROOT / "outputs" / "evaluation" / "generated-v1"
OUTPUT = ROOT / "outputs" / "evaluation" / "second-judge-v1"
SECOND_JUDGE = "qwen/qwen3.8-27b"


def strip_thinking(reply: str) -> str:
    return re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL)


def groq_completer(model: str, api_key: str, pause: float):
    from groq import Groq

    client = Groq(api_key=api_key, timeout=60, max_retries=0)

    def complete(system: str, user: str) -> str:
        time.sleep(pause)
        response = call_with_backoff(lambda: client.chat.completions.create(
            model=model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=0,
            max_tokens=2000,
            extra_body={"reasoning_effort": "none"},
        ))
        return strip_thinking(response.choices[0].message.content or "")

    return complete


def judge_all(first: list[dict], blocks_for, complete, done: dict[str, dict], save) -> list[dict]:
    """One record per first-judge record. Stops at the daily limit and leaves the rest without a verdict."""
    records, stopped = [], False
    for original in first:
        query_id = original["query_id"]
        record = done.get(query_id)
        if record is None or record["verdict"] is None:
            claims = [{key: claim[key] for key in ("claim_id", "text", "citations")} for claim in original["claims"]]
            record = {key: original[key] for key in ("query_id", "split", "category", "question")}
            record.update(claims=claims, verdict=None, judge_error="not_attempted")
            if not stopped and claims:
                try:
                    verdict = ae.judge_answer(original["question"], blocks_for(query_id), claims, complete)
                    record["judge_error"] = None if verdict else "unparseable_verdict"
                    if verdict:
                        record.update(verdict=verdict, claims=ae.judged_claims(claims, verdict))
                except RateLimitExhausted as error:
                    print("stopped:", error, flush=True)
                    stopped = True
                except Exception as error:
                    record["judge_error"] = type(error).__name__
                print(query_id, "judged" if record["verdict"] else record["judge_error"], flush=True)
        records.append(record)
        save(records)
    return records


def compare(first: list[dict], second: list[dict]) -> dict:
    """Agreement on the claims that both judges labelled."""
    by_id = {r["query_id"]: r for r in second if r["verdict"] is not None}
    pairs, both_first, both_second = [], [], []
    for record in first:
        other = by_id.get(record["query_id"])
        if record["verdict"] is None or other is None:
            continue
        both_first.append(record)
        both_second.append(other)
        for claim in record["claims"]:
            claim_id = claim["claim_id"]
            pairs.append((record["verdict"]["claims"][claim_id]["label"], other["verdict"]["claims"][claim_id]["label"]))
    supported = [(a == "supported", b == "supported") for a, b in pairs]
    return {
        "answers_compared": len(both_first),
        "four_labels": ae.label_agreement([a for a, _ in pairs], [b for _, b in pairs]),
        "supported_or_not": ae.label_agreement([str(a) for a, _ in supported], [str(b) for _, b in supported]),
        "label_pairs": {f"{a} / {b}": n for (a, b), n in sorted(Counter(pairs).items())},
        "first_judge": ae.summarize(both_first)[0] if both_first else None,
        "second_judge": ae.summarize(both_second)[0] if both_second else None,
    }


def summary_text(judge: str, total: int, comparison: dict) -> str:
    def share(value):
        return "n/a" if value is None else f"{value:.1%}"

    lines = ["# Second judge", "",
             f"Second judge `{judge}`, on the answers and evidence the first judge saw. "
             f"{comparison['answers_compared']} of {total} answers judged by both.", ""]
    if comparison["answers_compared"]:
        four, two = comparison["four_labels"], comparison["supported_or_not"]
        kappa = lambda v: "n/a" if v is None else f"{v:.2f}"  # noqa: E731
        lines += [
            "| | First judge | Second judge |", "|---|---:|---:|",
            f"| Claims supported | {share(comparison['first_judge']['supported_rate'])} | "
            f"{share(comparison['second_judge']['supported_rate'])} |",
            f"| Cited claims correct | {share(comparison['first_judge']['citation_correct_rate'])} | "
            f"{share(comparison['second_judge']['citation_correct_rate'])} |", "",
            f"Over {four['n']} claims the two agree on the four labels in {share(four['agreement'])} "
            f"(kappa {kappa(four['kappa'])}), and on supported or not in {share(two['agreement'])} "
            f"(kappa {kappa(two['kappa'])}).", "",
        ]
    return "\n".join(lines) + "\n"


def run(model: str, pause: float) -> dict:
    import pandas as pd

    from steam_review_rag.artifacts import ensure_artifacts

    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("Judging requires an explicitly configured GROQ_API_KEY")
    first = json.loads((FIRST / "answer_eval.json").read_text())
    records = [ae.refresh_record(r) for r in first["records"]]
    items = {q["query_id"]: q for q in json.loads((FIRST / "per_query.json").read_text())}
    ensure_artifacts(ROOT)
    corpus = pd.read_csv(ROOT / "outputs" / "rag" / "rag_corpus.csv", low_memory=False)
    by_id = corpus.assign(raw_row_id=corpus.raw_row_id.astype(str)).set_index("raw_row_id")

    def blocks_for(query_id):
        rows = evidence_for(items[query_id], by_id)
        return [ae.evidence_block(i, row) for i, row in enumerate(rows, start=1)]

    OUTPUT.mkdir(parents=True, exist_ok=True)
    report_path = OUTPUT / "second_judge.json"
    done = {}
    if report_path.exists():
        stored = json.loads(report_path.read_text())
        if stored["judge"] != model:
            raise ValueError(f"{report_path} holds verdicts of {stored['judge']}")
        done = {r["query_id"]: r for r in stored["records"]}

    def save(judged):
        rest = [done[r["query_id"]] for r in records[len(judged):] if r["query_id"] in done]
        report = {"judge": model, "first_judge": first["info"]["judge"],
                  "comparison": compare(records, judged + rest), "records": judged + rest}
        report_path.write_text(json.dumps(report, indent=2) + "\n")

    judged = judge_all(records, blocks_for, groq_completer(model, api_key, pause), done, save)
    comparison = compare(records, judged)
    (OUTPUT / "summary.md").write_text(summary_text(model, len(records), comparison))
    return comparison


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--judge-model", default=SECOND_JUDGE)
    parser.add_argument("--pause", type=float, default=20.0, help="Seconds between calls, to stay under the minute limit")
    args = parser.parse_args()
    print(json.dumps(run(args.judge_model, args.pause), indent=2))
