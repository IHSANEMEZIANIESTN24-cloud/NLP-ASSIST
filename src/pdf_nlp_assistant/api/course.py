"""Routes utilisées par l'application Next.js (dossier ``web/``)."""

from __future__ import annotations

import re
import tempfile
from collections.abc import Callable
from functools import wraps
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request, UploadFile
from pydantic import BaseModel, ConfigDict, Field, field_validator

from pdf_nlp_assistant.core.logging_config import get_logger
from pdf_nlp_assistant.course import ModelMissing, infer, intro, prep, vectors

router = APIRouter(prefix="/api/course", tags=["course"])
logger = get_logger("course")

MAX_TEXT = 50_000
MAX_PAGES = 100
Lang = Literal["auto", "fr", "en", "ar"]


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TextIn(Body):
    text: str = Field(min_length=1, max_length=MAX_TEXT)
    lang: Lang = "auto"

    @field_validator("text")
    @classmethod
    def straight_apostrophe(cls, value: str) -> str:
        """Les PDF contiennent « ’ », que spaCy étiquette mal en français : « L’ » devenait un nom propre."""
        return value.replace("’", "'")

    @property
    def language(self) -> str:
        return prep.detect_language(self.text) if self.lang == "auto" else self.lang


class MessageIn(Body):
    text: str = Field(min_length=1, max_length=2000)


class NormalizeIn(TextIn):
    lower: bool = True
    punctuation: bool = True
    emojis: bool = True
    abbreviations: bool = True
    mask_numbers: bool = False
    stopwords: bool = True
    custom_stopwords: list[str] = Field(default_factory=list, max_length=100)
    min_length: int = Field(default=0, ge=0, le=10)
    final: Literal["none", "stem", "lemma"] = "none"


class MatchIn(TextIn):
    kind: Literal["token", "phrase", "dependency"] = "token"
    phrases: list[str] = Field(default_factory=list, max_length=50)


class SentenceIn(Body):
    sentence: str = Field(min_length=1, max_length=300)


class DocsIn(Body):
    docs: list[str] = Field(min_length=1, max_length=40)
    n_min: int = Field(default=1, ge=1, le=3)
    n_max: int = Field(default=1, ge=1, le=3)


class EmbedIn(Body):
    docs: list[str] = Field(min_length=2, max_length=40)
    algo: Literal["cbow", "skipgram", "glove", "fasttext"] = "skipgram"
    dim: int = Field(default=10, ge=2, le=50)
    window: int = Field(default=2, ge=1, le=5)
    epochs: int = Field(default=50, ge=1, le=200)
    word: str = Field(default="", max_length=60)


class WindowIn(Body):
    docs: list[str] = Field(min_length=1, max_length=40)
    window: int = Field(default=2, ge=1, le=5)


class StepIn(Body):
    mode: Literal["cbow", "skipgram"] = "cbow"
    center: int = Field(default=1, ge=0, le=2)


class PairIn(Body):
    a: str = Field(min_length=1, max_length=2000)
    b: str = Field(min_length=1, max_length=2000)


class GenerateIn(Body):
    seed: str = Field(default="le capitaine", max_length=300)
    count: int = Field(default=40, ge=1, le=120)
    temperature: float = Field(default=0.8, ge=0.2, le=1.5)


class SummaryIn(TextIn):
    count: int = Field(default=3, ge=1, le=10)


def guarded(function: Callable[..., Any]) -> Callable[..., Any]:
    """Transforme les erreurs prévues en messages clairs, sans trace Python."""

    @wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        try:
            return function(*args, **kwargs)
        except ModelMissing as exc:
            raise HTTPException(503, str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc

    return wrapper


@router.get("/status")
def course_status() -> dict[str, Any]:
    return {"models": infer.status(), "results": infer.results(), "corpus": vectors.COURSE_CORPUS}


def _fix_arabic_order(path: Path, pages: list[dict[str, Any]]) -> None:
    """pdfplumber lit certains PDF arabes à l'envers : on garde alors la lecture de pypdf."""
    import pypdf

    arabic = [p for p in pages if re.search(r"[\u0621-\u064A]{2}", p["text"])]
    if not arabic:
        return
    reader = pypdf.PdfReader(path)
    for page in arabic:
        other = reader.pages[page["page_number"] - 1].extract_text()
        if prep.arabic_order_score(other) > prep.arabic_order_score(page["text"]):
            page["text"] = other
    reader.close()


@router.post("/extract")
def extract(request: Request, file: UploadFile) -> dict[str, Any]:
    """Extrait le texte d'un PDF. Le fichier n'est pas conservé."""
    import pdfplumber

    limit = request.app.state.pdfnlp.settings.limits.max_upload_size_mb
    data = file.file.read(limit * 1024 * 1024 + 1)
    if len(data) > limit * 1024 * 1024:
        raise HTTPException(413, f"Fichier trop volumineux (maximum {limit} Mo)")
    if b"%PDF" not in data[:1024]:
        raise HTTPException(415, "Ce fichier n'est pas un PDF")
    from pdf_nlp_assistant.modules.m02_extraction.native import extract_native

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "document.pdf"
        path.write_bytes(data)
        try:
            with pdfplumber.open(path) as pdf:
                total = len(pdf.pages)
            result = extract_native(path, document_id="web", settings=request.app.state.pdfnlp.settings,
                                    pages=range(1, min(total, MAX_PAGES) + 1))
            _fix_arabic_order(path, result["pages"])
        except Exception as exc:
            logger.exception("Extraction impossible")
            raise HTTPException(422, "Impossible de lire ce PDF. Il est peut-être protégé ou endommagé.") from exc
    pages = [{"page": p["page_number"], "text": p["text"]} for p in result["pages"]]
    text = "\n\n".join(p["text"] for p in pages if p["text"].strip())
    return {
        "filename": file.filename, "page_count": total, "pages": pages, "text": text[:MAX_TEXT],
        "truncated": len(text) > MAX_TEXT or total > MAX_PAGES,
        "scanned": not text.strip(), "language": prep.detect_language(text) if text.strip() else None,
    }


# ------------------------------------------------------------------ Introduction
@router.post("/eliza")
def eliza(body: MessageIn) -> dict[str, Any]:
    return intro.eliza(body.text)


@router.post("/regex")
def regex(body: MessageIn) -> dict[str, Any]:
    return intro.regex_demo(body.text)


# ------------------------------------------------------------------ Prétraitement
@router.post("/analyze")
@guarded
def analyze(body: TextIn) -> dict[str, Any]:
    return prep.analyze(body.text, body.language)


@router.post("/normalize")
@guarded
def normalize(body: NormalizeIn) -> dict[str, Any]:
    options = body.model_dump(exclude={"text", "lang"})
    return prep.normalize_steps(body.text, body.language, **options)


@router.post("/tokenize")
@guarded
def tokenize(body: TextIn) -> dict[str, Any]:
    return prep.compare_tokenizers(body.text, body.language)


@router.post("/nltk")
@guarded
def nltk_analysis(body: TextIn) -> dict[str, Any]:
    if body.language != "en":
        raise ValueError("Les modèles POS et NER de NLTK n'existent qu'en anglais")
    return prep.nltk_analysis(body.text)


@router.post("/stem")
@guarded
def stem(body: TextIn) -> dict[str, Any]:
    return {"language": body.language, "rows": prep.compare_stemmers(body.text, body.language)[:300]}


@router.post("/match")
@guarded
def match(body: MatchIn) -> dict[str, Any]:
    return prep.match(body.text, body.language, body.kind, body.phrases)


@router.post("/constituency")
@guarded
def constituency(body: SentenceIn) -> dict[str, Any]:
    return prep.constituency(body.sentence)


# ------------------------------------------------------------------ Représentation
@router.post("/bow")
@guarded
def bow(body: DocsIn) -> dict[str, Any]:
    vocab, matrix = vectors.bag_of_words(body.docs, body.n_min, max(body.n_min, body.n_max))
    return {"vocab": vocab, "matrix": matrix}


@router.post("/tfidf")
@guarded
def tfidf(body: DocsIn) -> dict[str, Any]:
    vocab, idf, matrix = vectors.tfidf_manual(body.docs)
    names, sk = vectors.sklearn_matrix(body.docs, "tfidf")
    return {
        "vocab": vocab, "idf": idf, "matrix": matrix, "sklearn": {"vocab": names, "matrix": sk},
        "tf": [[{"word": w, **v} for w, v in vectors.term_frequency(d).items()] for d in body.docs],
    }


@router.post("/cooccurrence")
@guarded
def cooccurrence(body: WindowIn) -> dict[str, Any]:
    vocab, x = vectors.cooccurrence([vectors.tokenize(d) for d in body.docs], body.window)
    if not vocab:
        raise ValueError("Le corpus ne contient aucun mot")
    if len(vocab) > 40:
        raise ValueError("Corpus trop grand pour afficher la matrice : 40 mots différents au maximum")
    return {"vocab": vocab, "matrix": x.tolist(), "probabilities": vectors.cooccurrence_probabilities(x).tolist()}


@router.post("/word2vec-step")
@guarded
def word2vec_step(body: StepIn) -> dict[str, Any]:
    return vectors.word2vec_step(body.mode, body.center)


@router.post("/embeddings")
@guarded
def embeddings(body: EmbedIn) -> dict[str, Any]:
    vocab, matrix, lookup = vectors.train_embeddings(body.docs, body.algo, body.dim, body.window, body.epochs)
    if len(vocab) > 400:
        raise ValueError("Corpus trop grand pour cette démonstration : 400 mots différents au maximum")
    sentence = [vectors.sentence_vector(d, lookup) for d in body.docs]
    word = body.word.lower().strip()
    vector = lookup(word) if word else None
    return {
        "vocab": list(vocab), "points": vectors.pca_2d(matrix),
        "sentences": [[round(vectors.cosine(u, v), 4) if u is not None and v is not None else None
                       for v in sentence] for u in sentence],
        "word": {"text": word, "in_vocab": word in vocab,
                 "vector": None if vector is None else [round(float(x), 4) for x in vector]} if word else None,
    }


@router.get("/neighbors")
@guarded
def neighbors(word: str) -> dict[str, Any]:
    if not word.strip() or len(word) > 60:
        raise ValueError("Donner un mot de 60 caractères au maximum")
    return infer.neighbors(word)


@router.post("/similarity")
@guarded
def similarity(body: PairIn) -> dict[str, Any]:
    return infer.similarity(body.a, body.b)


@router.post("/summary")
@guarded
def summary(body: SummaryIn) -> dict[str, Any]:
    sentences = prep.compare_tokenizers(body.text, body.language)["spacy_sentences"]
    sentences = [" ".join(s.split()) for s in sentences]
    return {"total": len(sentences), "sentences": vectors.summarize(sentences, body.count)}


# ------------------------------------------------------------------ Deep Learning
@router.post("/sentiment")
@guarded
def sentiment(body: TextIn) -> dict[str, Any]:
    if body.language == "ar":
        raise ValueError("Les modèles de sentiment sont entraînés en français et en anglais seulement")
    return infer.sentiment(body.text, body.language)


@router.post("/ner")
@guarded
def ner(body: TextIn) -> dict[str, Any]:
    return infer.ner(body.text)


@router.post("/generate")
@guarded
def generate(body: GenerateIn) -> dict[str, Any]:
    return infer.generate(body.seed, body.count, body.temperature)


@router.post("/translate")
@guarded
def translate(body: TextIn) -> dict[str, Any]:
    return {"sentences": infer.translate(body.text)}


@router.post("/spam")
@guarded
def spam(body: TextIn) -> dict[str, Any]:
    return infer.spam(body.text)
