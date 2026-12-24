# Steam Review Intelligence

[![Code, tests and evidence](https://github.com/dbechrakis/steam-reviews-nlp-rag/actions/workflows/evidence.yml/badge.svg)](https://github.com/dbechrakis/steam-reviews-nlp-rag/actions/workflows/evidence.yml)

**What are players actually complaining about?** Ask in plain language. The app finds the most relevant of **41,170 reviews across 241 games** and can write an answer that cites them.

**[Open the live explorer](https://dbechrakis-steam-explorer.streamlit.app/)** (may need a minute to wake up) · [Architecture](docs/architecture.md) · [Retrieval benchmark](evaluation/README.md) · [Validation](VALIDATION.md)

[![The explorer answering with cited player reviews](outputs/figures/live_app_gpt_oss.png)](https://dbechrakis-steam-explorer.streamlit.app/)

## Results

- **It reads the mood right.** The fine-tuned model labels **92.9%** of reviews correctly on games it never saw (macro F1 0.887), ahead of three simpler methods.
- **Its answers stay close to the reviews.** A language model acting as judge found **88.5%** of 399 claims supported and none unsupported. A [second judge](evaluation/README.md#a-second-judge-from-another-model-family-2026-12-22) said 95.2%.
- **Search cannot get worse silently.** Every change is tested on 80 questions, and one that lowers the quality is blocked.

## How it works

```mermaid
flowchart LR
    A["Question"] --> B["Bi-encoder<br/>+ FAISS search"]
    B --> C["Cross-encoder<br/>reranking"]
    C --> D["Top reviews,<br/>always shown"]
    D --> E["Optional cited answer<br/>(GPT-OSS 120B)"]
```

- **Evidence first.** The reviews are always shown, so a failed answer still leaves its sources.
- **Checked before loading.** Models, reviews and index are verified by hash.

## Run it

The search as an API, offline once built:

```bash
docker build -t steam-review-api .
docker run -p 8000:8000 steam-review-api    # add -e GROQ_API_KEY=... for /answer
```

The app:

```bash
python -m pip install -r deploy/requirements.txt
PYTHONPATH=src python -m steam_review_rag.artifacts
python -m streamlit run deploy/streamlit_app.py
```

Search works without a key. Written answers need `GROQ_API_KEY`. The endpoints are in [DETAILS.md](DETAILS.md#retrieval-api).

## Limits

- **40% of the claims carry no citation,** and no person has audited the judges yet.
- **Plain keyword search does as well** [on this benchmark](evaluation/README.md#would-plain-keyword-search-do-as-well), because every question names its game.

## My part

An MSc team project at The American College of Greece. I own notebooks 03 to 05: semantic search, the fine-tuned sentiment model with its explanations, and the two-stage retrieval with its evaluation. The API, the quality gate and the answer evaluation are my additions afterwards.

**Go deeper:** [Full write-up](DETAILS.md) · [Answer evaluation](evaluation/README.md#answer-evaluation-results-2026-10-30) · [Reproducing the notebooks](REPRODUCING.md) · [Deployment](DEPLOYMENT.md)

Built by [Dimitris Bechrakis](https://github.com/dbechrakis) and team · MIT for code, see [LICENSING.md](LICENSING.md)
