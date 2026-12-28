"""Représentation du texte et similarité."""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

COURSE_CORPUS = [
    "Je mange une pomme rouge", "Je bois un jus de pomme", "Une pomme est un fruit",
    "La banane est un fruit jaune", "Je mange une banane",
]


def tokenize(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def ngrams(tokens: list[str], n: int) -> list[str]:
    return [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def bag_of_words(docs: list[str], n_min: int = 1, n_max: int = 1) -> tuple[list[str], list[list[int]]]:
    """Matrice document-terme calculée à la main."""
    bags = [Counter(g for n in range(n_min, n_max + 1) for g in ngrams(tokenize(d), n)) for d in docs]
    vocab = sorted(set().union(*bags))
    return vocab, [[bag[w] for w in vocab] for bag in bags]


def term_frequency(doc: str) -> dict[str, dict[str, float]]:
    """Les trois variantes : brute, normalisée, logarithmique (log base 10)."""
    counts = Counter(tokenize(doc))
    total = sum(counts.values())
    return {w: {"raw": c, "normalized": c / total, "log": 1 + math.log10(c)} for w, c in counts.items()}


def tfidf_manual(docs: list[str]) -> tuple[list[str], list[float], list[list[float]]]:
    """TF normalisée × log10(N / nt), sans lissage."""
    vocab, matrix = bag_of_words(docs)
    counts = np.array(matrix, dtype=float).reshape(len(docs), len(vocab))
    idf = np.log10(len(docs) / np.maximum((counts > 0).sum(axis=0), 1))
    tf = counts / np.maximum(counts.sum(axis=1, keepdims=True), 1)
    return vocab, idf.tolist(), (tf * idf).tolist()


def sklearn_matrix(docs: list[str], kind: str, n_min: int = 1, n_max: int = 1) -> tuple[list[str], list[list[float]]]:
    cls = TfidfVectorizer if kind == "tfidf" else CountVectorizer
    vectorizer = cls(ngram_range=(n_min, n_max), token_pattern=r"(?u)\b\w+\b")
    matrix = vectorizer.fit_transform(docs).toarray()
    return vectorizer.get_feature_names_out().tolist(), matrix.tolist()


def cooccurrence(sentences: list[list[str]], window: int = 2, by_distance: bool = False) -> tuple[list[str], np.ndarray]:
    """Matrice X de GloVe. ``by_distance`` ajoute 1/distance."""
    vocab = list(dict.fromkeys(w for s in sentences for w in s))
    index = {w: i for i, w in enumerate(vocab)}
    x = np.zeros((len(vocab), len(vocab)))
    for sentence in sentences:
        for i, word in enumerate(sentence):
            for j in range(max(0, i - window), min(len(sentence), i + window + 1)):
                if i != j and sentence[j] != word:
                    x[index[word], index[sentence[j]]] += 1 / abs(i - j) if by_distance else 1
    return vocab, x


def cooccurrence_probabilities(x: np.ndarray) -> np.ndarray:
    """P(j|i) = Xij / Xi, avec Xi la somme de la ligne i."""
    return x / np.maximum(x.sum(axis=1, keepdims=True), 1e-12)


# Matrices W et W' de l'exemple chiffré : phrase « je mange pomme », fenêtre 1
WORD2VEC_WORDS = ["je", "mange", "pomme"]
WORD2VEC_WEIGHTS = {
    "cbow": ([[0.1, 0.0], [0.0, 0.1], [0.2, 0.2]], [[0.1, 0.0, 0.2], [0.0, 0.1, 0.1]]),
    "skipgram": ([[0.2, 0.0], [0.0, 0.2], [0.1, 0.1]], [[0.1, 0.1, 0.0], [0.0, 0.2, 0.1]]),
}


def word2vec_step(mode: str, center: int) -> dict:
    """Une prédiction complète de Word2Vec : one-hot, couche cachée, scores, softmax, perte."""
    w, out = (np.array(m) for m in WORD2VEC_WEIGHTS[mode])
    context = [i for i in (center - 1, center + 1) if 0 <= i < len(WORD2VEC_WORDS)]
    inputs, targets = (context, [center]) if mode == "cbow" else ([center], context)
    hidden = w[inputs].mean(axis=0)  # CBOW : moyenne des mots de contexte
    scores = hidden @ out
    exp = np.exp(scores)
    probs = exp / exp.sum()
    return {
        "words": WORD2VEC_WORDS, "inputs": inputs, "targets": targets, "w": w.tolist(), "w_out": out.tolist(),
        "one_hot": np.eye(len(w), dtype=int)[inputs].tolist(), "embeddings": w[inputs].tolist(),
        "hidden": hidden.tolist(), "scores": scores.tolist(), "exp": exp.tolist(), "z": float(exp.sum()),
        "probs": probs.tolist(), "loss": float(-np.log(probs[targets]).sum()),
    }


def train_glove(sentences: list[list[str]], dim: int = 10, window: int = 2, epochs: int = 100,
                lr: float = 0.05, x_max: float = 2, alpha: float = 0.75, seed: int = 42):
    """GloVe en NumPy : f(Xij) (wi·wj + bi + bj - log Xij)², par descente de gradient."""
    vocab, x = cooccurrence(sentences, window, by_distance=True)
    rng = np.random.default_rng(seed)
    size = len(vocab)
    w, c = rng.normal(0, 0.1, (size, dim)), rng.normal(0, 0.1, (size, dim))
    bw, bc = np.zeros(size), np.zeros(size)
    pairs = np.argwhere(x > 0)
    losses = []
    for _ in range(epochs):
        loss = 0.0
        for i, j in rng.permutation(pairs):
            weight = min(1.0, (x[i, j] / x_max) ** alpha)
            error = w[i] @ c[j] + bw[i] + bc[j] - math.log(x[i, j])
            loss += weight * error**2
            step = lr * 2 * weight * error
            w[i], c[j] = w[i] - step * c[j], c[j] - step * w[i]
            bw[i] -= step
            bc[j] -= step
        losses.append(loss)
    return vocab, w + c, losses


def train_embeddings(docs: list[str], algo: str, dim: int = 10, window: int = 2, epochs: int = 50):
    """Renvoie (vocabulaire, vecteurs, fonction mot → vecteur ou None)."""
    sentences = [t for t in (tokenize(d) for d in docs) if t]
    if algo == "glove":
        vocab, matrix, _ = train_glove(sentences, dim, window, epochs)
        table = dict(zip(vocab, matrix))
        return vocab, matrix, table.get
    from gensim.models import FastText, Word2Vec

    params = dict(sentences=sentences, vector_size=dim, window=window, min_count=1, epochs=epochs, seed=42, workers=1)
    model = FastText(sg=1, bucket=20_000, **params) if algo == "fasttext" else Word2Vec(sg=int(algo == "skipgram"), **params)
    vocab = model.wv.index_to_key

    def lookup(word: str):
        # FastText construit un vecteur même pour un mot jamais vu
        return model.wv[word] if algo == "fasttext" or word in model.wv.key_to_index else None

    return vocab, model.wv.vectors, lookup


def cosine(u, v) -> float:
    u, v = np.asarray(u, dtype=float), np.asarray(v, dtype=float)
    norm = np.linalg.norm(u) * np.linalg.norm(v)
    return float(u @ v / norm) if norm else 0.0


def sentence_vector(text: str, lookup):
    """Moyenne des vecteurs des mots connus."""
    vectors = [v for v in (lookup(w) for w in tokenize(text)) if v is not None]
    return np.mean(vectors, axis=0) if vectors else None


def pca_2d(matrix) -> list[list[float]]:
    x = np.asarray(matrix, dtype=float)
    x = x - x.mean(axis=0)
    if len(x) < 2:
        return [[0.0, 0.0] for _ in x]
    _, _, vt = np.linalg.svd(x, full_matrices=False)
    return (x @ vt[:2].T).tolist()


def summarize(sentences: list[str], count: int = 3) -> list[dict]:
    """Résumé extractif : phrases au plus fort TF-IDF moyen, remises dans l'ordre."""
    usable = [(i, s) for i, s in enumerate(sentences) if len(tokenize(s)) >= 5]
    if not usable:
        return []
    matrix = TfidfVectorizer(token_pattern=r"(?u)\b\w\w+\b").fit_transform([s for _, s in usable])
    totals = np.asarray(matrix.sum(axis=1)).ravel()
    lengths = np.maximum(np.diff(matrix.indptr), 1)
    scores = totals / lengths**0.5
    best = sorted(np.argsort(-scores)[:count])
    return [{"index": usable[k][0], "text": usable[k][1], "score": float(scores[k])} for k in best]
