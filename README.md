![tests](https://github.com/Gungun123405/risk-summarizer/actions/workflows/tests.yml/badge.svg)

# Client Risk Summarizer

A text analytics pipeline that classifies news articles by category, generates risk-focused summaries with an LLM, and extracts key entities (organizations, monetary values, percentages, dates). It was built to explore practical uses of classification, prompt engineering, and information extraction for client risk monitoring.

Frontend: [risk-summarizer-ui](https://github.com/Gungun123405/risk-summarizer-ui) (React + Vite)

## What it does

Given a news article, the API:
1. **Classifies** it (business, politics, sport, tech, entertainment) with a TF-IDF + Logistic Regression model. Very short or low-confidence inputs return `Uncertain / Out-of-domain`.
2. **Summarizes** it in two sentences with an LLM (Groq), using a **category-specific prompt** that frames "risk" for that kind of content (financial risk for business, regulatory risk for politics, brand exposure for sport and entertainment, and so on).
3. **Extracts entities** (ORG, MONEY, PERCENT, DATE) with spaCy.
4. Returns structured JSON.

```
React UI  --POST /analyze-->  FastAPI
                               |-- input validation (Pydantic)
                               |-- length guard + classifier (TF-IDF + LogReg)
                               |-- category-specific prompt --> Groq LLM --> summary
                               |-- spaCy NER --> entities
                               '--> JSON response
```

## Example

Request:
```json
{"text": "Shares in the bank fell 4% on Monday after the company reported a $2 billion loss and warned of tighter liquidity."}
```

Response (summary shortened):
```json
{
  "category": "business",
  "confidence": 0.97,
  "summary": "The bank announced a $2 billion loss and warned that liquidity would be tighter, which prompted a 4% drop in its shares. ...",
  "entities": {"ORG": [], "MONEY": ["$2 billion"], "PERCENT": ["4%"], "DATE": ["Monday"]}
}
```

Errors: `422` for blank, missing, or over-long text (limit 20,000 characters), and `502` with a safe message if the LLM call fails.

## Tech stack

- **Classification:** scikit-learn (TF-IDF, Logistic Regression in a single `Pipeline`)
- **Summarization:** Groq API (LLM inference)
- **Entity extraction:** spaCy (`en_core_web_sm`)
- **Backend:** FastAPI, Pydantic
- **Frontend:** React (Vite)
- **Testing / CI:** pytest, GitHub Actions
- **Data:** BBC News Archive (2,225 articles) + HuffPost News Category Dataset, filtered to five matching categories (about 68K articles after cleaning)

## Setup

```bash
python -m venv venv
venv\Scripts\activate        # Windows (macOS/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

Create a `.env` file in the project root (it is git-ignored; never commit it). Groq has a free tier at console.groq.com:

```
GROQ_API_KEY=your_key_here
# optional: comma-separated list of allowed frontend origins
# ALLOWED_ORIGINS=http://localhost:5173
```

The spaCy model is installed through `requirements.txt`, and the trained classifier (`classifier_pipeline.pkl`) is included in the repo.

## Run

```bash
python -m uvicorn api:app
```

Open `http://127.0.0.1:8000/docs` for the interactive API docs, and `GET /health` for a health check. To use the web interface, run the [frontend](https://github.com/Gungun123405/risk-summarizer-ui) (`npm install && npm run dev`) in a second terminal.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

26 tests cover input validation, error handling (including LLM failure), entity extraction, the length guard, and prompt building. The LLM is mocked, so the tests run offline and cost nothing. They run on every push through GitHub Actions.

## Evaluation

**Data:** 68,154 articles after removing 208 duplicate or conflicting-label rows. Stratified 70/30 split; test set of 20,447 articles. Hyperparameters (n-gram range, stop words, regularization) were tuned with 3-fold cross-validation on the training split only, and the test set was evaluated once.

| | Accuracy | Macro-F1 | Weighted-F1 |
|---|---|---|---|
| Baseline (unigram TF-IDF, C=1) | 0.872 | 0.813 | 0.876 |
| **Tuned (bigrams, English stop words, C=4), deployed** | **0.882** | **0.817** | **0.884** |

A majority-class baseline scores 52.8%.

Per-class results for the tuned model:

| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| business | 0.66 | 0.78 | 0.72 | 1,947 |
| entertainment | 0.90 | 0.90 | 0.90 | 5,317 |
| politics | 0.94 | 0.90 | 0.92 | 10,794 |
| sport | 0.84 | 0.89 | 0.86 | 1,671 |
| tech | 0.65 | 0.71 | 0.68 | 718 |

**By text length:** macro-F1 is 0.80 on texts of 60 words or fewer (19,534 test articles) and 0.91 on longer texts (913 articles). Tuning improved the larger classes but did not close the short-text gap. The long group is small, and length may also reflect the data source, so treat the gap as indicative.

### Error analysis

![Confusion matrix](evaluation/confusion_matrix.png)

The largest confusions are politics to business (532 articles), politics to entertainment (307), and entertainment to politics (266). Tech articles on policy or law are often predicted as politics, startup or marketing pieces as business, and business articles that mention tech companies as tech. Reading 30 errors suggests the model follows topic words rather than editorial angle, and some labels are ambiguous, so part of the remaining error is label noise.

**Reproduce:** `python clean_data.py` then `python classify.py`. This needs the source datasets, which are not included in the repo (`combined_news_data.csv` has `text` and `category` columns).

## Latency

Measured with `latency_check.py` on a local machine against the Groq free tier, using sequential requests (2 s apart) over six sample articles of varying length, with warm-up runs discarded. These are single-request latencies, not throughput under load.

| Stage | p50 | p95 | Samples |
|---|---|---|---|
| Classifier (TF-IDF + LogReg) | 3 ms | 4 ms | 15 |
| spaCy entity extraction | 17 ms | 92 ms | 15 |
| LLM summary (Groq) | 769 ms | 1,033 ms | 15 |
| **End to end (API)** | **748 ms** | **1,052 ms** | 21 |

The LLM call accounts for roughly 97% of the request time. p95 values come from small samples and are approximate.

## Docker

```bash
docker build -t risk-summarizer .
docker run --env-file .env -p 8000:8000 risk-summarizer
```

In `.env`, write `GROQ_API_KEY=...` without quotes. CI builds the image and checks that `/health` responds on every push.

## Limitations

- The classifier is **closed-set** (five categories), so out-of-domain input can still receive a confident-looking label. A minimum-length guard and a confidence threshold (0.4) reduce this. The threshold is a heuristic and has not been calibrated.
- Short texts score lower, especially business and tech.
- The BBC data dates from the 2000s, and HuffPost labels are editor-assigned, so some are ambiguous.
- Summary quality has not been measured quantitatively.
- This is a demo API: no authentication or rate limiting.

## A real problem I found and fixed

The first model, trained only on the BBC dataset (2,225 UK articles from the 2000s), misclassified a 2026 Indian political article ("BJP releases list of Rajya Sabha candidates...") as business, a domain-shift failure. I combined the BBC data with the HuffPost dataset, used `class_weight="balanced"` for the resulting imbalance, and then evaluated properly: removed duplicates, tuned with cross-validation, and analyzed errors by class and by text length. Accuracy on this more diverse task is 88.2%, compared with 96.9% on the narrower BBC-only task (different test sets, so not directly comparable).