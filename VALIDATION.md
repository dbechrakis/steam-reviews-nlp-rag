# Validation record

**Scope of the latest review.** Rerun in the review of 2026-11-14: the unit tests, the evidence check, the retrieval evidence check and lint. Recorded history and not rerun in that review: the sentiment models, the retrieval benchmark, the model-judged answer evaluation and the Docker image. No person has judged any claim yet. Command: `make check`, then `python scripts/verify_retrieval_evidence.py`.

Latest structural review: 2026-09-22 (UTC).

Checked saved CSV arithmetic, sample sizes and evaluation implementation; no retraining or live generation.

Historical records are not labelled as freshly reproduced results.

## September 2026 product-structure verification

- Reorganized the application into an installable `src/steam_review_rag` package.
- Preserved the Community Cloud entry point and root `app.py` compatibility path.
- Added focused tests for artifact integrity, evidence-prompt construction, and safe provider diagnostics.
- Revalidated all committed Python syntax, notebook structure, and saved result arithmetic.
- Installed the exact pinned CPU deployment dependencies under Python 3.12.
- Downloaded and hash-verified the three pinned retrieval artifacts again.
- Loaded the real 41,170-row corpus and matching FAISS index through Streamlit AppTest; the refactored deployment entry point started without exceptions and exposed the chat input.
- Did not download ML models, call Groq, retrain models, or modify recorded model results during this structural review.

## Streamlit deployment preparation

- Installed the pinned CPU app dependencies under Python 3.12.
- Downloaded and hash-verified all three original retrieval artifacts.
- Loaded 41,170 corpus rows, 241 game names and 41,170 FAISS vectors.
- Streamlit AppTest: entrypoint starts with no errors and exposes the chat input.
- AppTest with synthetic retrieval and a simulated provider failure: evidence
  remains available; no app exception. This is a failure-path test, not a model evaluation.
- Integrity checks reject incorrect sizes and hashes; evidence CI passes locally.
- Full semantic search remains unverified in this environment because model
  downloads encountered network timeouts. Groq generation is not tested without
  the owner's key. Community Cloud resource limits must be checked after deploy.

## Public deployment verification

Review date: 2026-09-06 (UTC).

- The owner verified the public Streamlit deployment using the prompt
  `What is a calm game to play after work?`.
- Retrieval returned five player reviews and GPT-OSS 120B produced a cited answer.
- A screenshot of the successful result is saved at
  `outputs/figures/live_app_gpt_oss.png`.
- The unavailable `llama-3.3-70b-versatile` option was removed after Groq returned
  `404 model_not_found`; the interface now exposes only the verified GPT-OSS model.
# Retrieval benchmark — September 30, 2026

Executed the live retrieval design on 80 versioned questions: 40 development and 40 holdout, with disjoint named-game sets. The run used the pinned original 41,170-review corpus and FAISS index, pinned embedding/reranker revisions and CPU inference. Every question ran through the original 20-candidate stage and reranking of that same pool. Committed per-query records, aggregate manifest and summary show measured game-coverage proxies, incomplete source-anchor recovery and warm latency. No generator request was made; citation correctness, claim support and abstention remain unjudged. Full source review text and credentials are not committed in the new benchmark output.

Eight new dependency-free tests distinguish correct game labels from source-anchor recovery, check two-game coverage, absent evidence slots, unsupported-query missing metrics, valid citation numbers versus factual support, latency interpolation and disjoint benchmark splits. Existing artifact, prompt and diagnostics tests also pass. CI recomputes aggregate proxy metrics from the per-query evidence and checks benchmark/corpus/model metadata without downloading models or calling a provider.

## Benchmark metadata edit — 2026-10-05

Edited the free-text `authoring` description in `evaluation/benchmark.json`. All other fields (80 questions, splits, source anchors, corpus hash and model revisions) were verified unchanged, and `benchmark_sha256` in the baseline manifest was updated to the edited file. The recorded retrieval results are unaffected.

## Retrieval API and regression gate — 2026-10-08

- Added a FastAPI service (`/health`, `/games`, `/search`, `/answer`) that wraps the unchanged `SteamReviewRAG` backend. `retrieval.py`, `prompting.py`, `evaluation.py` and the benchmark runner are byte-identical to the evidence baseline, so `verify_retrieval_evidence.py` still passes.
- 9 API contract tests use a deterministic in-memory backend. They cover input validation, rejection of unknown fields, cache hits, evidence-only mode, out-of-range citation detection, safe provider diagnostics and 503 on backend failure. 4 tests cover the regression gate itself.
- This environment could not reach Hugging Face, so the real-model benchmark rerun, the Docker build and the container queries run in the `Retrieval gate` workflow, not here. Their results are recorded below once that workflow has run.
- `Retrieval gate` run 37812438834 (GitHub Actions, CPU) reran all 80 questions with the real models. Every split/category metric matched the committed baseline exactly. The reranked top-5 reviews were identical for all 80 questions (mean Jaccard 1.000), and the maximum group warm-latency p95 was 1.75 s.
- In the same run the container failed at startup: artifacts written via `NamedTemporaryFile` are mode 0600, so the non-root user could not read them. The Dockerfile now opens read access.
- In run 37813089090 both jobs passed. The container started in 5.0 s and `/health` reported 41,170 reviews and 241 games. `/search` for "A relaxing farming game to play after work" returned Stardew Valley, Stardew Valley and Age of Empires II (Retired), and `/answer` returned evidence in evidence-only mode.

## Claim-level answer evaluation harness, 2026-10-28

- Added `src/steam_review_rag/answer_eval.py`, `scripts/evaluate_answers.py`, `tests/test_answer_eval.py` and the manual `Answer evaluation` workflow. No existing retrieval, prompting or benchmark file changed, so the recorded retrieval evidence is untouched.
- 20 tests cover claim splitting, strict validation of the judge reply, the rule that a valid citation number does not make an unsupported claim correct, answer-level bootstrap intervals, judge failures being counted, the evidence hash check, and agreement and kappa for the audit.
- The tests use a stub in place of the judge. They passed in an environment without model downloads or a Groq key.
- **First run, 2026-10-28, incomplete.** Run 40781781506 of the workflow generated 65 of 80 answers and judged 36 of them. The Groq free tier answered HTTP 429 for 15 generations and 27 judgments, and 2 judge replies were not valid JSON. No category was fully covered, comparison had no judged answer, and unsupported had one. The rates in `answer_eval_summary.md` from that run describe a non-random subset, so the README does not quote them.
- The follow-up change waits and retries on HTTP 429 and gives up when the provider asks for a wait above 10 minutes. It adds `--resume` and `--regenerate-failed` so a later run keeps finished verdicts and fills the rest. The summary now states when it is incomplete.
- **Resumed run, 2026-10-29, still incomplete.** All 80 benchmark questions now have a generated answer (15 were regenerated). 42 answers have a verdict. For the other 38 the judge model returned a rate limit that asked for a wait above 10 minutes, which looks like a daily token limit, so the run recorded them as missing. Comparison has 1 judged answer of 10 and unsupported has 5 of 10. No rate is quoted until every category is covered.
- **Second resume, 2026-10-29, still incomplete.** 63 of 80 answers have a verdict. Game-topic has 38 of 40 and named-game has 18 of 20, but comparison has 2 of 10 and unsupported has 5 of 10. The gaps are 14 judge calls that the provider limited with a long wait, 3 that were limited after retries and 4 replies that were not valid JSON. The questions with the least coverage are the ones that test comparisons and abstention, so the rates in the summary say little about those behaviours. The README still quotes no rate. Judge stability on 6 answers judged twice was 84.6% label agreement with kappa 0.33, which is low and too small a sample to trust.
- **Audit of the judge by a second model, 2026-10-29.** A language model other than the judge read 40 stratified claims from the run and labelled them. Agreement with the judge was 27 of 39 (69.2%, kappa 0.43). 11 of 12 disagreements were the judge being stricter, and none of the three contradicted labels held up. This is a model audit, not a human one. See `evaluation/audit/`.
- **Two harness bugs found by the audit and fixed.** Citations in fullwidth brackets (53 of 324 claims) were treated as uncited, and one title fragment was counted as a claim. Stored records are refreshed with the new rules on resume without calling the judge again. On the stored run the cited-claim share moves from 47% to 60% and the claim count from 324 to 323.
- **Third resume, 2026-10-30, near complete.** 77 of 80 answers have a verdict. The other 3 returned judge replies that were not valid JSON twice. Per category: comparison 10 of 10, unsupported 10 of 10, game-topic 38 of 40, named-game 19 of 20. The README now quotes the results with their limits. Claim support was 88.5% (95% CI 85 to 92) over 381 claims, 59% of claims carry a citation, and judge stability on 12 answers was 89.2% agreement with kappa 0.31.
- **The judge's abstain flag is wrong.** It was true for 1 of the 10 unanswerable questions. A reading of the same 10 answers by a language model (not a person) found a refusal that invents nothing in all 10. The summary column is renamed to "Judge abstain flag" and its text says it is unreliable. No abstention rate is derived from the flag.
- **Fourth resume, 2026-10-30, complete.** All 80 answers have a verdict. The three that failed (`topic-04-2`, `topic-08-2`, `game-16`) were judged on the first attempt once the judge call allowed 6,000 completion tokens, so truncation is the likely cause. The earlier replies were not recorded, so that is an inference. Final figures: 399 claims, 88.5% supported (95% CI 85 to 92), 10.8% partially supported, 0.8% contradicted (3 claims, all read again by a language model, not by a person), 60% of claims carry a citation. Judge stability on 13 answers judged twice was 87.5% agreement with kappa 0.24. The 77 earlier verdicts used the 2,000-token allowance and the 3 new ones the 6,000-token allowance.

## Research requirements partly pinned — 2026-11-14

- `requirements.txt` listed every package without a version. The packages that `requirements-api.txt` already pins for the serving environment (torch, faiss-cpu, sentence-transformers, transformers, pandas, groq) are now pinned to the same versions, so the research and serving environments agree on them.
- The other packages stay unpinned. The environment that produced the recorded notebook results was not saved, and a version chosen now could not be shown to reproduce them. The file says so.
- Nothing was rerun. The evidence workflow does not install this file, so its result is unchanged by this edit.

## Human audit sample built, not yet judged — 2026-11-14

- `scripts/make_human_audit.py` builds a blind sample of 60 judged claims with their evidence from the pinned corpus (every review's hash is checked against the run) and a key with the judge's labels. It also scores a filled sample. Three tests cover the scoring and that the sample has no judge column.
- No person has judged the claims. The README statements that the 88.5% is model-judged and not yet checked by a person stay true. They change only after the file is filled and scored.

## Wider lint rules — 2026-11-14

- Ruff now selects E, F, I, UP, B and SIM in `pyproject.toml`, with line length (E501), zip without strict (B905) and a loop variable used in a closure (B023, two places left as they are) ignored. The Makefile and the evidence workflow use that configuration. Before this the check selected syntax errors and unused names only.
- Findings were fixed automatically, mostly import order, in every file except six. `scripts/evaluate_answers.py`, `scripts/evaluate_retrieval.py` and four modules under `src/steam_review_rag/` have their SHA-256 recorded in the committed evaluation runs, so changing a byte would break the provenance check. They are exempt from the import and upgrade rules in `pyproject.toml`. A first version of this change touched them and the provenance check failed. It was caught by `scripts/verify_retrieval_evidence.py` and corrected. No behaviour changed. The 72 unit tests, the evidence check and the retrieval evidence check pass. The retrieval benchmark, the Docker image and the notebooks were not rerun.

## The app now serves the benchmarked model revisions — 2026-12-22

- The API pinned the encoder and the reranker to the revisions the benchmark measured. The Streamlit app did not. It loaded whatever the two model names pointed to on the Hub that day, so the CI gate did not cover what the app served.
- Both now start from `load_serving_backend` in `src/steam_review_rag/serving.py`. A test checks the revisions and that neither has a loader of its own.
- `scripts/evaluate_retrieval.py` still writes the older note "the live app retains its existing model-ID defaults" into its manifest. That was true for the recorded runs. The file's hash is part of their provenance, so it was left as it is.
- Two places said an answer reading was done "by hand". It was done by a language model, and the text now says so.
- Not rerun: the retrieval benchmark locally. The retrieval gate runs it with the real models on the pull request.

## Keyword search as a baseline — 2026-12-22

- Added BM25 and a rank-based hybrid as baselines (`src/steam_review_rag/keyword.py`, `scripts/compare_keyword_search.py`). One run on the pinned corpus with the pinned reranker, on CPU. The semantic side is read from the stored `baseline-v1` records and was not rerun.
- Neither alternative is measurably better or worse on the 70 questions with a target game. The live search is unchanged. The holdout questions had been looked at before, so this is a comparison and not a fresh test.

## Second judge from another family — 2026-12-22

- `qwen/qwen3.8-27b` judged the 80 stored answers on GitHub Actions (run 51169162177), with no failures. The answers, the evidence and the first judge's labels were not changed.
- It supports 95.2% of 399 claims against 88.5% for the first judge. They agree on 87.0% of labels with kappa 0.15, so the two seldom fault the same claims. Both are models, and no person has judged any claim yet.
