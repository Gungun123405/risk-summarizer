import logging
import os
from pathlib import Path

import joblib
import spacy
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from groq import Groq
from pydantic import BaseModel, Field, field_validator

from prompts import build_prompt

load_dotenv()
logger = logging.getLogger("risk_summarizer")

# ---------- Configuration ----------
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "classifier_pipeline.pkl"
LLM_MODEL = "openai/gpt-oss-20b"
CONFIDENCE_THRESHOLD = 0.4
MIN_WORDS = 6  # confirm with the accuracy-by-length table from classify.py
UNCERTAIN_LABEL = "Uncertain / Out-of-domain"
MAX_TEXT_CHARS = 20000
RELEVANT_LABELS = ["ORG", "MONEY", "PERCENT", "DATE"]

# Comma-separated list; set ALLOWED_ORIGINS in production to your frontend URL
ALLOWED_ORIGINS = [
    o.strip()
    for o in os.environ.get(
        "ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000",
    ).split(",")
    if o.strip()
]

# ---------- Models loaded once at startup ----------
nlp = spacy.load("en_core_web_sm")
model = joblib.load(MODEL_PATH)  # one Pipeline: TF-IDF + Logistic Regression

# ---------- Groq client, created on first use ----------
_client = None


def get_client():
    global _client
    if _client is None:
        api_key = os.environ.get("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set")
        _client = Groq(api_key=api_key, timeout=30.0, max_retries=2)
    return _client


# ---------- App ----------
app = FastAPI(title="Client Risk Summarizer")

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class ArticleRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)

    @field_validator("text")
    @classmethod
    def not_blank(cls, value):
        if not value.strip():
            raise ValueError("text must not be blank")
        return value


class AnalyzeResponse(BaseModel):
    category: str
    confidence: float
    summary: str
    entities: dict[str, list[str]]


class SummarizationError(Exception):
    """Raised when the LLM call fails or returns nothing usable."""


# ---------- Pipeline functions ----------
def classify_article(text, threshold=CONFIDENCE_THRESHOLD):
    probabilities = model.predict_proba([text])[0]
    predicted_index = int(probabilities.argmax())
    confidence = float(probabilities[predicted_index])
    predicted_label = str(model.classes_[predicted_index])

    too_short = len(text.split()) < MIN_WORDS
    if too_short or confidence < threshold:
        return UNCERTAIN_LABEL, confidence
    return predicted_label, confidence


def _clean(text):
    # Normalize special spaces and curly apostrophes the LLM sometimes emits
    return (
        text.strip()
        .replace("\u202f", " ")
        .replace("\u00a0", " ")
        .replace("\u2019", "'")
    )


def summarize_article(text, category):
    prompt = build_prompt(category, text)
    try:
        response = get_client().chat.completions.create(
            model=LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
        )
    except Exception as exc:
        logger.exception("Groq request failed")
        raise SummarizationError("LLM request failed") from exc

    content = response.choices[0].message.content
    if not content or not content.strip():
        raise SummarizationError("LLM returned an empty response")
    return _clean(content)


def extract_entities(text):
    doc = nlp(text)
    found = {label: set() for label in RELEVANT_LABELS}
    for ent in doc.ents:
        if ent.label_ in found:
            found[ent.label_].add(ent.text)
    return {label: sorted(values) for label, values in found.items()}


# ---------- Routes ----------
@app.get("/")
def root():
    return {"service": "Client Risk Summarizer", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(request: ArticleRequest):
    text = request.text
    category, confidence = classify_article(text)

    try:
        summary = summarize_article(text, category)
    except SummarizationError:
        raise HTTPException(
            status_code=502,
            detail="Summarization service is temporarily unavailable.",
        )

    return {
        "category": category,
        "confidence": confidence,
        "summary": summary,
        "entities": extract_entities(text),
    }