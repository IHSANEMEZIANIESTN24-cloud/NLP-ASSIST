"""Entraînement des modèles.

    python -m pdf_nlp_assistant.course.train spam sentiment-en sentiment-fr ner generation seq2seq vectors

Les poids vont dans ``storage/models/course/`` et les scores dans ``docs/resultats/``.
``--quick`` fait un essai de quelques secondes sur peu de données, sans rien enregistrer.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
import time
import zipfile
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from pdf_nlp_assistant.course import DATA, MODELS, RESULTS
from pdf_nlp_assistant.course.nets import (
    BOS,
    EOS,
    PAD,
    TAGS,
    UNK,
    BiLSTMTagger,
    LanguageModel,
    RNNClassifier,
    Seq2Seq,
    TextCNN,
)

SEED = 42
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
QUICK = False


def seed_all() -> None:
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


def save(name: str, payload: dict, results: dict | None = None) -> None:
    if QUICK:
        print("essai rapide :", name, results)
        return
    if payload:
        MODELS.mkdir(parents=True, exist_ok=True)
        torch.save(payload, MODELS / f"{name}.pt")
    if results is not None:
        RESULTS.mkdir(parents=True, exist_ok=True)
        text = json.dumps(results, ensure_ascii=False, indent=2)
        (RESULTS / f"{name}.json").write_text(text + "\n", encoding="utf-8")
        print(name, text)


def build_vocab(sentences, size: int, min_count: int = 2, specials=("<pad>", "<unk>")) -> list[str]:
    counts = Counter(w for s in sentences for w in s)
    return list(specials) + [w for w, c in counts.most_common(size) if c >= min_count]


def pad(rows: list[list[int]]) -> tuple[torch.Tensor, torch.Tensor]:
    lengths = torch.tensor([max(1, len(r)) for r in rows])
    x = torch.zeros(len(rows), int(lengths.max()), dtype=torch.long)
    for i, r in enumerate(rows):
        x[i, : len(r)] = torch.tensor(r, dtype=torch.long)
    return x, lengths


def batches(lengths: list[int], size: int, shuffle: bool):
    """Regroupe les textes de longueur proche pour limiter le padding."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i] + (random.random() * 10 if shuffle else 0))
    groups = [order[i : i + size] for i in range(0, len(order), size)]
    if shuffle:
        random.shuffle(groups)
    return groups


def binary_scores(gold, pred) -> dict:
    """Scores de la classe 1. Matrice : lignes = classe réelle, colonnes = classe prédite."""
    from sklearn.metrics import confusion_matrix

    (tn, fp), (fn, tp) = confusion_matrix(gold, pred, labels=[0, 1]).tolist()
    precision, recall = tp / max(tp + fp, 1), tp / max(tp + fn, 1)
    return {
        "accuracy": round((tp + tn) / (tp + tn + fp + fn), 4), "precision": round(precision, 4),
        "recall": round(recall, 4), "f1": round(2 * tp / max(2 * tp + fp + fn, 1), 4),
        "confusion": [[tn, fp], [fn, tp]],
    }


def number(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def percent(x: float) -> str:
    return f"{100 * x:.1f} %".replace(".", ",")


def cpu_state(model) -> dict:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


# ------------------------------------------------------------------ SPAM (TP1)
def train_spam() -> None:
    import joblib
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import (
        StratifiedKFold,
        cross_val_score,
        learning_curve,
        train_test_split,
    )
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import make_pipeline
    from sklearn.svm import LinearSVC

    data = pd.read_parquet(DATA / "TP1" / "sms_spam.parquet")
    total = len(data)
    data["key"] = data.sms.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    data = data.drop_duplicates("key")
    x_train, x_test, y_train, y_test = train_test_split(
        data.sms, data.label, test_size=0.2, stratify=data.label, random_state=SEED)
    folds = StratifiedKFold(5, shuffle=True, random_state=SEED)
    models = {
        "Naive Bayes": MultinomialNB(alpha=0.1),
        "Régression logistique": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "SVM linéaire": LinearSVC(class_weight="balanced"),
    }
    results, best = {}, None
    for name, estimator in models.items():
        # Le TF-IDF est dans le pipeline : il est réappris dans chaque fold.
        pipe = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True), estimator)
        cv = cross_val_score(pipe, x_train, y_train, cv=folds, scoring="f1")
        pipe.fit(x_train, y_train)
        # Pas d'époques ici : la courbe montre l'effet du nombre de messages d'entraînement.
        sizes, on_train, on_val = learning_curve(
            pipe, x_train, y_train, cv=folds, scoring="f1", train_sizes=np.linspace(0.1, 1, 8),
            shuffle=True, random_state=SEED)
        results[name] = {
            "kfold_f1_mean": round(cv.mean(), 4), "kfold_f1_std": round(cv.std(), 4),
            **binary_scores(y_test, pipe.predict(x_test)),
            "train": binary_scores(y_train, pipe.predict(x_train)),
            "curve": [{"messages": int(n), "train_f1": round(a, 4), "val_f1": round(b, 4)}
                      for n, a, b in zip(sizes, on_train.mean(1), on_val.mean(1))],
        }
        if best is None or cv.mean() > best[0]:  # choix sur la validation croisée, pas sur le test
            best = (cv.mean(), name, pipe)
    MODELS.mkdir(parents=True, exist_ok=True)
    if not QUICK:
        joblib.dump({"name": best[1], "pipeline": best[2]}, MODELS / "spam.joblib")
    save("spam", {}, {
        "dataset": "SMS Spam Collection", "rows": total, "after_dedup": len(data), "train": len(x_train),
        "test": len(x_test), "spam_share": round(float(data.label.mean()), 4), "selected": best[1],
        "preparation": [
            ["Messages bruts", f"{number(total)}, étiquetés spam ou normal"],
            ["Doublons retirés", (f"{number(total - len(data))} messages identiques, sans tenir compte des majuscules et des espaces ; "
                                 f"il en reste {number(len(data))}")],
            ["Découpage", (f"{number(len(x_train))} messages pour le train, {number(len(x_test))} pour le test, "
                          "avec la même part de spam")],
            ["Déséquilibre", f"{percent(data.label.mean())} de spam ; la régression logistique et le SVM donnent plus de poids aux spams"],
            ["Représentation", "TF-IDF sur les mots et les paires de mots, réappris dans chaque fold"],
        ],
        "settings": [["Validation", "K-Fold stratifié, k = 5"], ["TF-IDF", "1-grams et 2-grams, TF logarithmique"],
                     ["Naive Bayes", "alpha = 0,1"], ["Critère de choix", "meilleur F1 moyen en K-Fold"]],
        "models": results,
    })


# ---------------------------------------------------------- Sentiment (4 modèles)
MAX_LEN = 300


def sentiment_tokens(text: str) -> list[str]:
    return re.findall(r"[^\W_]+(?:'[^\W_]+)?|[!?]", text.replace("<br />", " ").replace("’", "'").lower())


def sentiment_ids(tokens: list[str], index: dict[str, int]) -> list[int]:
    """Garde la fin du texte : c'est souvent là que se trouve l'avis."""
    return [index.get(w, UNK) for w in tokens[-MAX_LEN:]] or [UNK]


def load_reviews(lang: str):
    if lang == "en":
        train = pd.read_parquet(DATA / "SENTIMENT/imdb/train.parquet")
        test = pd.read_parquet(DATA / "SENTIMENT/imdb/test.parquet")
    else:
        train, test = (pd.read_parquet(DATA / f"SENTIMENT/allocine/{s}.parquet").rename(columns={"review": "text"})
                       for s in ("train", "test"))
    raw = (len(train), len(test))
    test = test.drop_duplicates("text")
    train = train.drop_duplicates("text")
    unique = len(train)
    train = train[~train.text.isin(set(test.text))]
    counts = {"raw_train": raw[0], "raw_test": raw[1], "train_duplicates": raw[0] - unique,
              "test_duplicates": raw[1] - len(test), "overlap": unique - len(train)}
    train = train.sample(frac=1, random_state=SEED)
    if QUICK:
        train, test = train[:2000], test.sample(500, random_state=SEED)
    cut = len(train) // 10
    return train[cut:], train[:cut], test, counts


def train_sentiment(lang: str) -> None:
    train, val, test, counts = load_reviews(lang)
    tokens = [sentiment_tokens(t) for t in train.text]
    vocab = build_vocab(tokens, 20_000)
    index = {w: i for i, w in enumerate(vocab)}
    sets = {"train": [sentiment_ids(t, index) for t in tokens]}
    for name, frame in (("val", val), ("test", test)):
        sets[name] = [sentiment_ids(sentiment_tokens(t), index) for t in frame.text]
    sizes = [len(t) for t in tokens]
    unknown = sum(ids.count(UNK) for ids in sets["test"]) / sum(map(len, sets["test"]))
    # Partie fixe du train, de la taille de la validation : elle sert à tracer la courbe d'entraînement.
    sets["train_part"] = sets["train"][: len(val)]
    labels = {n: torch.tensor(f.label.to_numpy(), dtype=torch.float) for n, f in (("train", train), ("val", val), ("test", test))}

    labels["train_part"] = labels["train"][: len(val)]

    def predict(model, name: str, masked: bool) -> tuple[torch.Tensor, float]:
        """Classes prédites et perte moyenne, sans dropout."""
        model.eval()
        logits = torch.zeros(len(sets[name]))
        with torch.no_grad():
            for ids in batches([len(r) for r in sets[name]], 512, False):
                x, n = pad([sets[name][i] for i in ids])
                if not masked:
                    x = F.pad(x, (0, MAX_LEN - x.size(1)))
                logits[ids] = model(x.to(DEVICE), n).cpu()
        return (logits > 0).float(), float(F.binary_cross_entropy_with_logits(logits, labels[name]))

    configs = {"cnn": None, "rnn": "rnn", "lstm": "lstm", "gru": "gru"}
    if lang == "en":
        configs["lstm_sans_masque"] = "lstm"
    report, states = {}, {}
    for name, kind in configs.items():
        seed_all()
        masked = name != "lstm_sans_masque"
        model = (TextCNN(len(vocab)) if kind is None else RNNClassifier(len(vocab), kind, mask=masked)).to(DEVICE)
        optim = torch.optim.Adam(model.parameters(), lr=5e-4 if kind == "rnn" else 1e-3)
        best, best_state, wait, history, start = 0.0, None, 0, [], time.time()
        curve = []
        for epoch in range(1 if QUICK else 12):
            model.train()
            # sans masque : lots mélangés et complétés à 300, comme dans l'ancien notebook
            order = batches([len(r) for r in sets["train"]], 64, True)
            for ids in order:
                rows = [sets["train"][i] for i in ids]
                x, n = pad(rows)
                if not masked:
                    x = F.pad(x, (0, MAX_LEN - x.size(1)))
                loss = F.binary_cross_entropy_with_logits(model(x.to(DEVICE), n), labels["train"][ids].to(DEVICE))
                optim.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optim.step()
            point = {"epoch": epoch + 1}
            for key, part in (("train", "train_part"), ("val", "val")):
                pred, loss = predict(model, part, masked)
                acc = float((pred == labels[part]).float().mean())
                point |= {f"{key}_loss": round(loss, 4), f"{key}_accuracy": round(acc, 4)}
            curve.append(point)
            history.append(round(acc, 4))
            print(lang, name, epoch, history[-1], f"{time.time() - start:.0f}s", flush=True)
            if acc > best:
                best, best_state, wait, kept = acc, copy.deepcopy(model.state_dict()), 0, epoch + 1
            elif (wait := wait + 1) >= 2:
                break
        model.load_state_dict(best_state)
        seconds = round(time.time() - start)
        scores = {part: binary_scores(labels[part], predict(model, part, masked)[0]) for part in ("train", "val", "test")}
        if masked:
            states[name] = cpu_state(model)
        report[name] = {"test_accuracy": scores["test"]["accuracy"], "test_f1": scores["test"]["f1"], "val_accuracy": history,
                        "seconds": seconds, "parameters": sum(p.numel() for p in model.parameters()),
                        "best_epoch": kept, "curve": curve, **scores}
    dataset = "IMDB" if lang == "en" else "Allociné"
    save(f"sentiment_{lang}", {"vocab": vocab, "states": states}, {
        "dataset": dataset, "train": len(train), "validation": len(val),
        "test": len(test), "vocabulary": len(vocab), "max_len": MAX_LEN, "seed": SEED, "device": DEVICE,
        "preparation": [
            ["Avis bruts", (f"{number(counts['raw_train'])} pour le train, {number(counts['raw_test'])} pour le test, "
                           "étiquetés positif ou négatif")],
            ["Doublons retirés", f"{number(counts['train_duplicates'])} dans le train, {number(counts['test_duplicates'])} dans le test"],
            ["Fuite retirée", f"{number(counts['overlap'])} avis du train présents aussi dans le test"],
            ["Découpage", (f"10 % du train gardés pour la validation : {number(len(train))} train, {number(len(val))} validation, "
                          f"{number(len(test))} test")],
            ["Équilibre des classes", f"{percent(train.label.mean())} d'avis positifs dans le train, {percent(test.label.mean())} dans le test"],
            ["Nettoyage", "balises HTML <br /> retirées, tout en minuscules, ponctuation retirée sauf « ! » et « ? »"],
            ["Vocabulaire", (f"{number(len(vocab))} entrées, apprises sur le train seulement ; "
                            f"{percent(unknown)} des mots du test sont inconnus")],
            ["Longueur", f"{MAX_LEN} derniers mots gardés ; {percent(float(np.mean([n > MAX_LEN for n in sizes])))} des avis du train sont coupés"],
        ],
        "settings": [["CNN", "Embedding → convolutions de 2, 3 et 4 mots (100 filtres chacune) → 1-max pooling → Dropout → Dense"],
                     ["RNN simple, LSTM, GRU", "Embedding → une couche récurrente de 128 unités → Dropout → Dense"],
                     ["Perte", "entropie croisée binaire"], ["Optimiseur", "Adam, 0,001 (0,0005 pour le RNN simple)"],
                     ["Lot", "64 avis"], ["Embedding", "128 dimensions"], ["Dropout", "0,5"],
                     ["Arrêt", "après 2 époques sans progrès en validation, 12 au plus"]],
        "models": report,
    })


# --------------------------------------------------------------- NER (Bi-LSTM-CRF)
MAX_CHARS = 20


def spans(tags: list[str]) -> set[tuple[int, int, str]]:
    """Entités (début, fin, type) d'une suite BIO. Un I- mal placé ouvre une entité."""
    found, start, kind = set(), None, None
    for i, tag in enumerate([*tags, "O"]):
        if start is not None and (tag[:2] != "I-" or tag[2:] != kind):
            found.add((start, i, kind))
            start = None
        if tag != "O" and start is None:
            start, kind = i, tag[2:]
    return found


def tag_batch(sentences: list[list[str]], words: dict[str, int], chars: dict[str, int]):
    w, lengths = pad([[words.get(t.lower(), UNK) for t in s] for s in sentences])
    c = torch.zeros(len(sentences), w.size(1), MAX_CHARS, dtype=torch.long)
    for i, s in enumerate(sentences):
        for j, t in enumerate(s):
            ids = [chars.get(ch, UNK) for ch in t[:MAX_CHARS]]
            c[i, j, : len(ids)] = torch.tensor(ids)
    return w, c, lengths


def train_ner() -> None:
    def load(split: str):
        rows = []
        for lang in ("fr", "en", "ar"):
            d = pd.read_parquet(DATA / f"NER_WIKIANN/{lang}/{split}.parquet")
            rows += [(lang, list(t), list(map(int, g))) for t, g in zip(d.tokens, d.ner_tags) if len(t)]
        return rows

    train, val, test = load("train"), load("validation"), load("test")
    held = {tuple(t) for _, t, _ in val + test}
    before = len(train)
    train = [r for r in train if tuple(r[1]) not in held]
    if QUICK:
        train, val, test = train[::60], val[::60], test[::60]
    vocab = build_vocab(([w.lower() for w in t] for _, t, _ in train), 60_000)
    char_vocab = build_vocab((ch for ch in ("".join(t) for _, t, _ in train)), 500)
    words, chars = ({w: i for i, w in enumerate(v)} for v in (vocab, char_vocab))

    def prepare(rows, size, shuffle):
        for ids in batches([len(r[1]) for r in rows], size, shuffle):
            w, c, n = tag_batch([rows[i][1] for i in ids], words, chars)
            yield ids, w, c, n, pad([rows[i][2] for i in ids])[0]

    def mean_loss(model, rows) -> float:
        """Par mot pour le softmax, par phrase pour le CRF : les deux ne se comparent pas."""
        model.eval()
        total = count = 0
        with torch.no_grad():
            for ids, w, c, n, y in prepare(rows, 512, False):
                size = len(ids) if model.crf else int(n.sum())
                total += float(model.loss(w.to(DEVICE), c.to(DEVICE), n, y.to(DEVICE))) * size
                count += size
        return round(total / count, 4)

    def evaluate(model, rows) -> dict:
        model.eval()
        confusion = np.zeros((len(TAGS), len(TAGS)), dtype=int)  # mot par mot
        count = {k: [0, 0, 0] for k in ("all", "fr", "en", "ar", "PER", "ORG", "LOC")}
        invalid = 0
        for ids, w, c, n, _ in prepare(rows, 512, False):
            for i, path in zip(ids, model.predict(w.to(DEVICE), c.to(DEVICE), n)):
                pred = [TAGS[t] for t in path]
                np.add.at(confusion, (rows[i][2], path), 1)
                invalid += any(t[0] == "I" and (j == 0 or pred[j - 1][2:] != t[2:]) for j, t in enumerate(pred))
                p, g = spans(pred), spans([TAGS[t] for t in rows[i][2]])
                for key in ("all", rows[i][0]):
                    for k, v in enumerate((len(p & g), len(p), len(g))):
                        count[key][k] += v
                for key in ("PER", "ORG", "LOC"):
                    a, b = ({e for e in found if e[2] == key} for found in (p, g))
                    for k, v in enumerate((len(a & b), len(a), len(b))):
                        count[key][k] += v
        out = {}
        for key, (tp, p, g) in count.items():
            precision, recall = tp / max(p, 1), tp / max(g, 1)
            out[key] = {"precision": round(precision, 4), "recall": round(recall, 4),
                        "f1": round(2 * precision * recall / max(precision + recall, 1e-9), 4)}
        return out | {"invalid_sentences": invalid, "token_accuracy": round(float(np.trace(confusion) / confusion.sum()), 4),
                      "confusion": confusion.tolist()}

    # Partie fixe du train, pour tracer la courbe d'entraînement.
    train_part = random.Random(SEED).sample(train, min(len(train), 200 if QUICK else 10_000))

    report, states = {}, {}
    for name, crf in (("bilstm", False), ("bilstm_crf", True)):
        seed_all()
        model = BiLSTMTagger(len(vocab), len(char_vocab), crf=crf).to(DEVICE)
        optim = torch.optim.Adam(model.parameters(), lr=1e-3)
        best, state, wait, history, start = 0.0, None, 0, [], time.time()
        curve = []
        for epoch in range(1 if QUICK else 12):
            model.train()
            for _, w, c, n, y in prepare(train, 64, True):
                w[(torch.rand(w.shape) < 0.05) & (w != PAD)] = UNK  # apprend à gérer les mots inconnus
                loss = model.loss(w.to(DEVICE), c.to(DEVICE), n, y.to(DEVICE))
                optim.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                optim.step()
            f1 = evaluate(model, val)["all"]["f1"]
            history.append(f1)
            curve.append({"epoch": epoch + 1, "train_loss": mean_loss(model, train_part), "val_loss": mean_loss(model, val),
                          "train_f1": evaluate(model, train_part)["all"]["f1"], "val_f1": f1})
            print("ner", name, epoch, f1, f"{time.time() - start:.0f}s", flush=True)
            if f1 > best or state is None:
                best, state, wait, kept = f1, copy.deepcopy(model.state_dict()), 0, epoch + 1
            elif (wait := wait + 1) >= 2:
                break
        model.load_state_dict(state)
        seconds = round(time.time() - start)
        report[name] = evaluate(model, test) | {
            "val_f1": history, "seconds": seconds, "parameters": sum(p.numel() for p in model.parameters()),
            "best_epoch": kept, "curve": curve,
            "train": evaluate(model, train), "val": evaluate(model, val)}
        states[name] = cpu_state(model)
    save("ner", {"vocab": vocab, "chars": char_vocab, "states": states}, {
        "dataset": "WikiANN fr + en + ar", "train": len(train), "removed_overlap": before - len(train),
        "validation": len(val), "test": len(test), "metric": "par entité", "seed": SEED, "tags": TAGS,
        "preparation": [
            ["Phrases brutes", (f"{number(before)} train, {number(len(val))} validation, {number(len(test))} test ; "
                               "un tiers par langue, découpage officiel")],
            ["Fusion", "français, anglais et arabe réunis : même source (Wikipédia) et mêmes étiquettes"],
            ["Fuite retirée", (f"{number(before - len(train))} phrases du train présentes aussi en validation ou en test ; "
                              f"il en reste {number(len(train))}")],
            ["Étiquettes", "schéma BIO à 7 étiquettes : O, puis B et I pour PER, ORG et LOC"],
            ["Vocabulaire", f"{number(len(vocab))} mots en minuscules et {number(len(char_vocab))} caractères, appris sur le train"],
            ["Mots inconnus", "5 % des mots du train masqués au hasard, pour apprendre à les gérer"],
        ],
        "settings": [["Architecture", "mots + caractères → Bi-LSTM → Dense, puis softmax ou CRF"],
                     ["Perte", "entropie croisée par mot (Bi-LSTM) ; -log P de la suite entière (CRF)"],
                     ["Optimiseur", "Adam, 0,001"], ["Lot", "64 phrases"], ["Embedding", "128 dimensions, plus 64 filtres sur les caractères"],
                     ["LSTM", "160 unités par sens"], ["Dropout", "0,5"],
                     ["Arrêt", "après 2 époques sans progrès du F1 en validation, 12 au plus"]],
        "models": report,
    })


# --------------------------------------------------------------- Génération de texte
def novels() -> list[list[str]]:
    """Les mots de chaque roman."""
    found = []
    for path in sorted((DATA / "GENERATION").glob("*.txt")):
        raw = path.read_text(encoding="utf-8-sig")
        raw = raw.split("*** START OF", 1)[-1].split("***", 1)[-1].split("*** END OF", 1)[0]
        text = raw.replace("_", "").replace("’", "'").lower()
        found.append(re.findall(r"\w+'|\w+(?:-\w+)*|[.,;:!?]", text))
    return found


def train_generation() -> None:
    seed_all()
    books = novels()
    if QUICK:
        books = [b[:20_000] for b in books]
    # Dans chaque roman : 90 % du début pour le train, puis 5 % de validation et 5 % de test.
    parts = {"train": [], "val": [], "test": []}
    for book in books:
        a, b = int(len(book) * 0.90), int(len(book) * 0.95)
        for name, piece in (("train", book[:a]), ("val", book[a:b]), ("test", book[b:])):
            parts[name] += piece
    vocab = build_vocab([parts["train"]], 12_000, 2)
    index = {w: i for i, w in enumerate(vocab)}
    size, seq = 32, 40
    grids, unknown = {}, {}
    for name, words in parts.items():
        ids = torch.tensor([index.get(w, UNK) for w in words])
        unknown[name] = float((ids == UNK).float().mean())
        n = len(ids) // size
        grids[name] = ids[: n * size].view(size, n).to(DEVICE)
    model = LanguageModel(len(vocab)).to(DEVICE)
    optim = torch.optim.Adam(model.parameters(), lr=2e-3)

    def run(data, learn: bool) -> tuple[float, float, float]:
        """Perte par mot, part de mots suivants trouvés au premier essai et dans les cinq premiers."""
        model.train(learn)
        state, total, count, first, five = None, 0.0, 0, 0, 0
        with torch.set_grad_enabled(learn):
            for i in range(0, data.size(1) - 1, seq):
                x, y = data[:, i : i + seq], data[:, i + 1 : i + 1 + seq]
                x = x[:, : y.size(1)]
                out, state = model(x, state)
                state = tuple(s.detach() for s in state)
                loss = F.cross_entropy(out.reshape(-1, out.size(2)), y.reshape(-1))
                if learn:
                    optim.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                    optim.step()
                else:
                    hits = out.topk(5, dim=2).indices == y.unsqueeze(2)
                    first, five = first + int(hits[:, :, 0].sum()), five + int(hits.sum())
                total, count = total + loss.item() * y.numel(), count + y.numel()
        return total / count, first / count, five / count

    best, state, wait, history, curve, start = 1e9, None, 0, [], [], time.time()
    train_part = grids["train"][:, : grids["val"].size(1)]
    for epoch in range(1 if QUICK else 30):
        run(grids["train"], True)
        loss, on_train = run(grids["val"], False)[0], run(train_part, False)[0]
        curve.append({"epoch": epoch + 1, "train_loss": round(on_train, 4), "val_loss": round(loss, 4),
                      "train_perplexity": round(float(np.exp(on_train)), 1), "val_perplexity": round(float(np.exp(loss)), 1)})
        history.append(round(float(np.exp(loss)), 1))
        print("generation", epoch, "perplexité", history[-1], flush=True)
        if loss < best:
            best, state, wait, kept = loss, copy.deepcopy(model.state_dict()), 0, epoch + 1
        elif (wait := wait + 1) >= 3:
            break
    model.load_state_dict(state)
    seconds, scores = round(time.time() - start), {}
    for name, data in grids.items():
        loss, first, five = run(data, False)
        scores[name] = {"loss": round(loss, 4), "perplexity": round(float(np.exp(loss)), 1),
                        "top1": round(first, 4), "top5": round(five, 4), "words": len(parts[name]), "unknown": round(unknown[name], 4)}
    save("generation", {"vocab": vocab, "state": cpu_state(model)}, {
        "dataset": "3 romans de Jules Verne (Gutenberg)", "tokens": sum(map(len, books)), "vocabulary": len(vocab),
        "val_perplexity": history, "best_perplexity": round(float(np.exp(best)), 1), "seed": SEED,
        "preparation": [
            ["Texte brut", f"3 romans, {number(sum(map(len, books)))} mots et signes"],
            ["Nettoyage", "en-têtes et licence du projet Gutenberg retirés, tout en minuscules, apostrophes unifiées"],
            ["Découpage", "dans chaque roman, 90 % du début pour le train, puis 5 % de validation et 5 % de test : "
                          + ", ".join(number(len(parts[k])) for k in ("train", "val", "test"))],
            ["Vocabulaire", (f"{number(len(vocab))} entrées (mots vus au moins 2 fois dans le train) ; "
                            f"{percent(unknown['test'])} des mots du test sont inconnus")],
            ["Séquences", "le modèle lit 40 mots à la fois et prédit chaque mot suivant"],
        ],
        "settings": [["Architecture", "Embedding (256) → LSTM (256) → Dropout → Dense softmax"], ["Perte", "entropie croisée"],
                     ["Optimiseur", "Adam, 0,002"], ["Lot", "32 séquences"], ["Dropout", "0,5"],
                     ["Arrêt", "après 3 époques sans progrès en validation, 30 au plus"]],
        "models": {"lstm_generation": {
            "seconds": seconds, "parameters": sum(p.numel() for p in model.parameters()),
            "best_epoch": kept, "curve": curve, **scores}},
    })


# --------------------------------------------------------------------- Seq2Seq en → fr
def pair_tokens(text: str) -> list[str]:
    return re.findall(r"\w+'\w+|\w+'|\w+(?:-\w+)*|[.,!?]", text.lower().replace("’", "'"))


def french_tokens(text: str) -> list[str]:
    return re.findall(r"\w+'|\w+(?:-\w+)*|[.,!?]", text.lower().replace("’", "'"))


def train_seq2seq() -> None:
    from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu

    seed_all()
    with zipfile.ZipFile(DATA / "SEQ2SEQ" / "fra-eng.zip") as archive:
        lines = archive.read("fra.txt").decode("utf-8").splitlines()
    groups: dict[tuple, set] = {}
    kept = 0
    for line in lines:
        en, fr = line.split("\t")[:2]
        a, b = tuple(pair_tokens(en)), tuple(french_tokens(fr))
        if 1 < len(a) <= 10 and len(b) <= 14:
            groups.setdefault(a, set()).add(b)
            kept += 1
    # Une phrase anglaise a souvent plusieurs traductions : on découpe par phrase anglaise.
    sources = sorted(groups)
    random.shuffle(sources)
    if QUICK:
        sources = sources[:3000]
    n = len(sources) // 50
    test, val = sources[:n], sources[n : 2 * n]
    pairs = [(a, b) for a in sources[2 * n :] for b in sorted(groups[a])]
    special = ("<pad>", "<unk>", "<s>", "</s>")
    src_vocab = build_vocab((a for a, _ in pairs), 12_000, 2, special)
    tgt_vocab = build_vocab((b for _, b in pairs), 18_000, 2, special)
    src, tgt = ({w: i for i, w in enumerate(v)} for v in (src_vocab, tgt_vocab))
    model = Seq2Seq(len(src_vocab), len(tgt_vocab)).to(DEVICE)
    optim = torch.optim.Adam(model.parameters(), lr=1e-3)

    def bleu(rows) -> tuple[float, list]:
        model.eval()
        hyps = []
        for i in range(0, len(rows), 256):
            x, lengths = pad([[src.get(w, UNK) for w in a] for a in rows[i : i + 256]])
            hyps += [[tgt_vocab[t] for t in r] for r in model.translate(x.to(DEVICE), lengths)]
        refs = [[list(b) for b in groups[a]] for a in rows]
        return corpus_bleu(refs, hyps, smoothing_function=SmoothingFunction().method1) * 100, hyps

    def tensors(rows):
        x, lengths = pad([[src.get(w, UNK) for w in a] for a, _ in rows])
        y, _ = pad([[BOS, *(tgt.get(w, UNK) for w in b), EOS] for _, b in rows])
        return x.to(DEVICE), lengths, y.to(DEVICE)

    def forced(rows) -> tuple[float, float]:
        """Perte et part de mots justes quand le décodeur reçoit la bonne traduction jusque-là."""
        model.eval()
        total = good = count = 0
        with torch.no_grad():
            for i in range(0, len(rows), 256):
                x, lengths, y = tensors(rows[i : i + 256])
                out, gold = model(x, lengths, y[:, :-1]), y[:, 1:]
                mask = gold != PAD
                total += float(F.cross_entropy(out[mask], gold[mask], reduction="sum"))
                good += int((out.argmax(2) == gold)[mask].sum())
                count += int(mask.sum())
        return round(total / count, 4), round(good / count, 4)

    # Partie fixe du train, de la taille de la validation, pour la courbe et le score d'entraînement.
    parts = {"train": sources[2 * n : 3 * n], "val": val, "test": test}
    part_pairs = {k: [(a, b) for a in rows for b in sorted(groups[a])] for k, rows in parts.items()}
    best, state, wait, history, curve, start = -1.0, None, 0, [], [], time.time()
    for epoch in range(1 if QUICK else 15):
        model.train()
        for ids in batches([len(a) for a, _ in pairs], 128, True):
            x, lengths, y = tensors([pairs[i] for i in ids])
            out = model(x, lengths, y[:, :-1])
            loss = F.cross_entropy(out.reshape(-1, out.size(2)), y[:, 1:].reshape(-1), ignore_index=PAD)
            optim.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
        score = bleu(val)[0]
        history.append(round(score, 2))
        curve.append({"epoch": epoch + 1, "train_loss": forced(part_pairs["train"])[0], "val_loss": forced(part_pairs["val"])[0],
                      "train_bleu": round(bleu(parts["train"])[0], 2), "val_bleu": history[-1]})
        print("seq2seq", epoch, "BLEU", history[-1], f"{time.time() - start:.0f}s", flush=True)
        if score > best:
            best, state, wait, kept_epoch = score, copy.deepcopy(model.state_dict()), 0, epoch + 1
        elif (wait := wait + 1) >= 2:
            break
    model.load_state_dict(state)
    seconds, scores = round(time.time() - start), {}
    for name, rows in parts.items():
        loss, accuracy = forced(part_pairs[name])
        scores[name] = {"bleu": round(bleu(rows)[0], 2), "loss": loss, "word_accuracy": accuracy, "sentences": len(rows)}
    score, hyps = bleu(test)
    by_length = []
    for low, high in ((2, 4), (5, 6), (7, 8), (9, 10)):
        rows = [a for a in test if low <= len(a) <= high]
        by_length.append({"words": f"{low} à {high}", "sentences": len(rows), "bleu": round(bleu(rows)[0], 2)})
    save("seq2seq", {"src": src_vocab, "tgt": tgt_vocab, "state": cpu_state(model)}, {
        "dataset": "Tatoeba en → fr (phrases de 10 mots au plus)", "train_pairs": len(pairs), "validation": len(val),
        "test": len(test), "test_bleu": round(score, 2), "val_bleu": history, "seed": SEED, "test_by_length": by_length,
        "preparation": [
            ["Paires brutes", f"{number(len(lines))} paires anglais-français"],
            ["Phrases courtes seulement", (f"2 à 10 mots en anglais et 14 au plus en français : {number(kept)} paires gardées, "
                                          f"soit {number(len(groups))} phrases anglaises différentes")],
            ["Découpage", (f"par phrase anglaise, pour qu'une phrase et ses autres traductions restent ensemble : "
                          f"{number(len(pairs))} paires de train, {number(len(val))} phrases de validation, {number(len(test))} de test")],
            ["Nettoyage", "tout en minuscules, apostrophes unifiées, ponctuation séparée des mots"],
            ["Vocabulaire", f"{number(len(src_vocab))} mots anglais et {number(len(tgt_vocab))} mots français, appris sur le train"],
            ["Marques", "<s> au début et </s> à la fin de chaque phrase française"],
        ],
        "settings": [["Architecture", "encodeur LSTM (512) → vecteur de contexte → décodeur LSTM (512), sans attention"],
                     ["Perte", "entropie croisée, padding ignoré"], ["Optimiseur", "Adam, 0,001"], ["Lot", "128 paires"],
                     ["Embedding", "256 dimensions"], ["Dropout", "0,3"],
                     ["Arrêt", "après 2 époques sans progrès du BLEU en validation, 15 au plus"]],
        "models": {"seq2seq": {
            "seconds": seconds, "parameters": sum(p.numel() for p in model.parameters()),
            "best_epoch": kept_epoch, "curve": curve, **scores}},
        "examples": [{"en": " ".join(a), "model": " ".join(h), "reference": " ".join(sorted(groups[a])[0])}
                     for a, h in list(zip(test, hyps))[:8]],
    })


# --------------------------------------------------- Word2Vec, FastText, GloVe (français)
def train_vectors() -> None:
    from gensim.models import FastText, Word2Vec

    seed_all()
    text = pd.read_parquet(DATA / "SENTIMENT/allocine/train.parquet").review
    raw = len(text)
    text = text.drop_duplicates()
    sentences = [re.findall(r"[^\W\d_]+", t.lower()) for t in text[: 3000 if QUICK else None]]
    params = dict(sentences=sentences, vector_size=100, window=5, min_count=20, epochs=5, seed=SEED, workers=4)
    tables, seconds = {}, {}
    for name, make in (
        ("cbow", lambda: Word2Vec(sg=0, **params)), ("skipgram", lambda: Word2Vec(sg=1, **params)),
        ("fasttext", lambda: FastText(sg=1, bucket=100_000, **params)),
    ):
        start = time.time()
        wv = make().wv
        seconds[name] = round(time.time() - start)
        print(name, seconds[name], "s", len(wv), flush=True)
        words = wv.index_to_key[:20_000]
        tables[name] = (words, wv[words])
        if name == "fasttext" and not QUICK:
            MODELS.mkdir(parents=True, exist_ok=True)
            wv.lifecycle_events = None  # sinon gensim y écrit le chemin du dossier
            wv.save(str(MODELS / "fasttext.kv"))
    start = time.time()
    *tables["glove"], glove_loss = glove_gpu(sentences, 10_000, 100, 5)
    seconds["glove"] = round(time.time() - start)
    save("vectors", {k: {"words": w, "matrix": torch.tensor(np.asarray(m), dtype=torch.float)} for k, (w, m) in tables.items()}, {
        "dataset": "Allociné (critiques de films)", "reviews": len(sentences), "words": sum(map(len, sentences)),
        "dimension": 100, "window": 5, "seconds": seconds, "vocabulary": {k: len(w) for k, (w, _) in tables.items()},
        **vector_report(raw, len(sentences), tables, glove_loss),
    })


def vector_report(raw: int, reviews: int, tables: dict, glove_loss: list[float]) -> dict:
    neighbors = {}
    for word in ("excellent", "acteur", "triste", "musique"):
        for name, (words, matrix) in tables.items():
            unit = matrix / np.maximum(np.linalg.norm(matrix, axis=1, keepdims=True), 1e-9)
            order = np.argsort(-(unit @ unit[words.index(word)]))[1:6]
            neighbors.setdefault(word, {})[name] = [words[i] for i in order]
    return {
        "preparation": [
            ["Avis bruts", f"{number(raw)} avis du train d'Allociné, sans leurs étiquettes"],
            ["Doublons retirés", f"{number(raw - reviews)} ; il reste {number(reviews)} avis"],
            ["Nettoyage", "tout en minuscules, lettres seulement : ni chiffres ni ponctuation"],
            ["Vocabulaire", "Word2Vec et FastText : mots vus au moins 20 fois, 20 000 gardés ; GloVe : 10 000 mots les plus fréquents"],
            ["Découpage", "aucun : ces modèles apprennent sans étiquettes"],
        ],
        "settings": [["Dimension", "100"], ["Fenêtre", "5 mots de chaque côté"], ["Époques", "5 pour Word2Vec et FastText, 15 pour GloVe"],
                     ["GloVe", "x max = 100, alpha = 0,75, Adagrad 0,05"]],
        "glove_loss": glove_loss, "neighbors": neighbors,
    }


def glove_gpu(sentences, size: int, dim: int, window: int, epochs: int = 15):
    """Même formule que ``vectors.train_glove``, par lots et avec Adagrad."""
    vocab = [w for w, _ in Counter(w for s in sentences for w in s).most_common(size)]
    index = {w: i for i, w in enumerate(vocab)}
    v = len(vocab)
    flat = []
    for s in sentences:
        flat += [index.get(w, -1) for w in s] + [-1] * window  # sépare les critiques
    ids = torch.tensor(flat, device=DEVICE)
    x = torch.zeros(v * v, device=DEVICE)
    for d in range(1, window + 1):
        a, b = ids[:-d], ids[d:]
        ok = (a >= 0) & (b >= 0)
        for i, j in ((a[ok], b[ok]), (b[ok], a[ok])):
            x += torch.bincount(i * v + j, minlength=v * v).float() / d
    keys = torch.nonzero(x).squeeze(1)
    values = x[keys]
    del x
    row, col = keys // v, keys % v
    target, weight = values.log(), (values / 100).clamp(max=1) ** 0.75
    w, c = (((torch.rand(v, dim, device=DEVICE) - 0.5) / dim).requires_grad_() for _ in range(2))
    bw, bc = (torch.zeros(v, device=DEVICE, requires_grad=True) for _ in range(2))
    optim, history = torch.optim.Adagrad([w, c, bw, bc], lr=0.05), []
    for epoch in range(epochs):
        order, total = torch.randperm(len(keys), device=DEVICE), 0.0
        for part in order.split(16_384):
            i, j = row[part], col[part]
            error = (w[i] * c[j]).sum(1) + bw[i] + bc[j] - target[part]
            loss = (weight[part] * error**2).sum()
            optim.zero_grad()
            loss.backward()
            optim.step()
            total += loss.detach()
        history.append(round(float(total) / len(keys), 4))
        print("glove", epoch, history[-1], flush=True)
    return vocab, (w + c).detach().cpu().numpy(), history


TASKS = {
    "spam": train_spam, "sentiment-en": lambda: train_sentiment("en"), "sentiment-fr": lambda: train_sentiment("fr"),
    "ner": train_ner, "generation": train_generation, "seq2seq": train_seq2seq, "vectors": train_vectors,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tasks", nargs="+", choices=list(TASKS))
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    QUICK = args.quick
    for task in args.tasks:
        TASKS[task]()
