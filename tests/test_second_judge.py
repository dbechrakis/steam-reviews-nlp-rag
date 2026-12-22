import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import second_judge as sj  # noqa: E402


def first_record(query_id, labels):
    claims = [{"claim_id": f"c{i}", "text": f"Claim {i} [1].", "citations": [1], "label": label,
               "cited": True, "citation_ok": label == "supported"}
              for i, label in enumerate(labels, start=1)]
    return {"query_id": query_id, "split": "dev", "category": "game_topic", "question": "q", "claims": claims,
            "verdict": {"abstains": False,
                        "claims": {c["claim_id"]: {"label": c["label"], "supporting": [1]} for c in claims}}}


def reply(labels):
    return json.dumps({"abstains": False, "claims": [{"id": f"c{i}", "label": label, "supporting": [1]}
                                                     for i, label in enumerate(labels, start=1)]})


class SecondJudgeTests(unittest.TestCase):
    def judge(self, first, replies, done=None):
        replies = list(replies)

        def complete(system, user):
            item = replies.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        return sj.judge_all(first, lambda _: ["[1] review"], complete, done or {}, lambda _: None)

    def test_agreement_counts_only_claims_both_judged(self):
        first = [first_record("a", ["supported", "supported"]), first_record("b", ["unsupported"])]
        second = self.judge(first, [reply(["supported", "partially_supported"]), "no json", "no json", "no json"])
        result = sj.compare(first, second)
        self.assertEqual(result["answers_compared"], 1)
        self.assertEqual(result["four_labels"]["agreement"], 0.5)
        self.assertEqual(result["label_pairs"],
                         {"supported / partially_supported": 1, "supported / supported": 1})

    def test_the_daily_limit_stops_the_run_and_the_next_run_fills_the_rest(self):
        first = [first_record(name, ["supported"]) for name in ("a", "b", "c")]
        half = self.judge(first, [reply(["supported"]), sj.RateLimitExhausted("daily limit")])
        self.assertEqual([r["verdict"] is not None for r in half], [True, False, False])
        rest = self.judge(first, [reply(["supported"])] * 2, {r["query_id"]: r for r in half})
        self.assertEqual(sj.compare(first, rest)["answers_compared"], 3)

    def test_thinking_is_removed_before_the_reply_is_read(self):
        self.assertEqual(sj.strip_thinking("<think>{not json}\nmore</think>{}"), "{}")

    def test_the_summary_of_an_empty_run_has_no_table(self):
        self.assertNotIn("|", sj.summary_text("m", 3, sj.compare([], [])))


if __name__ == "__main__":
    unittest.main()
