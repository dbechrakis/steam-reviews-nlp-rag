# Steam Review Intelligence: NLP, Explainability & RAG

[![Code, tests and evidence](https://github.com/dbechrakis/steam-reviews-nlp-rag/actions/workflows/evidence.yml/badge.svg)](https://github.com/dbechrakis/steam-reviews-nlp-rag/actions/workflows/evidence.yml)

**What are players actually complaining about?** Ask a question in plain language and get the most relevant reviews out of **41,170 reviews across 241 games**, plus an optional answer that cites them.

**[Open the live explorer](https://dbechrakis-steam-explorer.streamlit.app/)** · [Architecture](docs/architecture.md) · [Retrieval benchmark](evaluation/README.md) · [Validation](VALIDATION.md)

[![The explorer answering with cited player reviews](outputs/figures/live_app_gpt_oss.png)](https://dbechrakis-steam-explorer.streamlit.app/)

The live explorer runs on free hosting and sleeps when nobody uses it. If it shows a wake-up button, press it and allow about a minute.

## Results

- **Sentiment:** fine-tuned DistilBERT reaches **0.887 macro F1** (92.9% accuracy) on games it never saw in training, ahead of TF-IDF, Word2Vec and Sentence-BERT.
- **Answers stay close to the evidence:** an LLM judge rated **88.5%** of 399 answer claims as supported and none as unsupported. A [second judge from another model family](evaluation/README.md#a-second-judge-from-another-model-family-2026-12-22) rated 95.2%.
- **Search cannot get worse silently:** a CI gate reruns an 80-question benchmark with the real models and blocks any change that lowers retrieval quality.
- **Honest about the gaps:** 40% of claims carry no citation, and no person has audited the judge's labels yet. Plain keyword search [matches the semantic search](evaluation/README.md#would-plain-keyword-search-do-as-well) on this benchmark, because every question names its game.

## How it works

```mermaid
flowchart LR
    A["Question"] --> B["Bi-encoder<br/>+ FAISS search"]
    B --> C["Cross-encoder<br/>reranking"]
    C --> D["Top reviews,<br/>always shown"]
    D --> E["Optional cited answer<br/>(GPT-OSS 120B)"]
```

- **Evidence first.** The reviews are always visible, so if generation fails the user still gets the answer's sources.
- **Pinned and verified.** Model revisions, the corpus and the index are checked by size and hash before loading.
- **The key never leaves the server.** Unknown request fields are rejected and provider errors become safe diagnostics.

## Retrieval API

The same retriever runs as a Dockerised FastAPI service with the models baked in and offline at runtime.

```bash
docker build -t steam-review-api .
docker run -p 8000:8000 steam-review-api    # add -e GROQ_API_KEY=... for /answer
```

| Endpoint | Purpose |
|---|---|
| `POST /search` | Question → up to 8 reranked reviews with scores |
| `POST /answer` | The same evidence plus a cited answer, with every `[n]` checked against the evidence |
| `GET /games` | The 241 games and their review counts |
| `GET /health` | Corpus size, cache and whether answers are enabled |

## Run the app locally

```bash
python -m pip install -r deploy/requirements.txt
PYTHONPATH=src python -m steam_review_rag.artifacts
python -m streamlit run deploy/streamlit_app.py
```

Add `GROQ_API_KEY` to enable generated answers. Without it, search still works.

## My part

An MSc team project at The American College of Greece. I own notebooks 03 to 05: embeddings and semantic search, DistilBERT fine-tuning with SHAP explanations, and the two-stage retrieval with its evaluation. The API, the CI gate and the answer evaluation are my portfolio additions.

## Go deeper

[Full write-up](DETAILS.md) · [Answer evaluation](evaluation/README.md#answer-evaluation-results-2026-10-30) · [Reproducing the notebooks](REPRODUCING.md) · [Deployment](DEPLOYMENT.md)

Built by [Dimitris Bechrakis](https://github.com/dbechrakis) and team · MIT for code, see [LICENSING.md](LICENSING.md)
