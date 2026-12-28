"""Prétraitement des données textuelles."""

from __future__ import annotations

import re
import string
from collections import Counter
from functools import lru_cache

import nltk
import spacy
from nltk.stem import (
    LancasterStemmer,
    PorterStemmer,
    SnowballStemmer,
    WordNetLemmatizer,
)
from spacy.language import Language
from spacy.matcher import DependencyMatcher, Matcher, PhraseMatcher
from spacy.util import filter_spans

from pdf_nlp_assistant.course import ROOT, ModelMissing
from pdf_nlp_assistant.modules.m04_preprocessing.stopwords import stopwords_for

SPACY_MODELS = {"fr": "fr_core_news_sm", "en": "en_core_web_sm"}
STANZA_DIR = ROOT / "storage" / "models" / "stanza"
NLTK_LANG = {"fr": "french", "en": "english", "ar": "arabic"}

EMOJI = re.compile(
    "[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u200D\U0001F1E6-\U0001F1FF]+"
)
NUMBER = re.compile(r"(?<!\w)\d+(?:[.,\s]\d+)*(?!\w)")
PUNCT = string.punctuation + "«»“”‘’…–—•،؛؟"
ABBREVIATIONS = {
    "en": {"U.S.A.": "USA", "U.S.": "US", "Dr.": "Doctor", "Mr.": "Mister", "&": "and", "w/": "with"},
    "fr": {"M.": "Monsieur", "Mme": "Madame", "Dr.": "Docteur", "etc.": "et cetera", "&": "et"},
    "ar": {"د.": "دكتور", "هـ": "هجري"},
}


def arabic_order_score(text: str) -> int:
    """Positif si les mots arabes sont dans le bon sens.

    Un mot arabe commence souvent par « ال » et finit souvent par « ة », jamais l'inverse.
    """
    words = re.findall(r"[\u0621-\u064A]+", text)
    return sum(w.startswith("ال") + w.endswith("ة") - w.endswith("لا") - w.startswith("ة") for w in words)


def detect_language(text: str) -> str:
    """Arabe selon l'écriture, sinon français ou anglais selon les mots vides."""
    arabic = len(re.findall(r"[\u0600-\u06FF]", text))
    if arabic > len(re.findall(r"[A-Za-zÀ-ÿ]", text)):
        return "ar"
    words = re.findall(r"[a-zà-ÿ]+", text.lower())
    score = {lang: sum(w in stopwords_for(lang) for w in words) for lang in ("fr", "en")}
    return "en" if score["en"] > score["fr"] else "fr"


@lru_cache(maxsize=3)
def get_nlp(lang: str):
    if lang == "ar":  # spaCy n'a pas de modèle arabe officiel : pipeline vide
        nlp = spacy.blank("ar")
        nlp.add_pipe("sentencizer", config={"punct_chars": [".", "!", "?", "؟"]})
        return nlp
    try:
        return spacy.load(SPACY_MODELS[lang])
    except OSError as exc:
        raise ModelMissing(f"Modèle spaCy {SPACY_MODELS[lang]} non installé") from exc


@lru_cache(maxsize=1)
def get_stanza_ar():
    if not (STANZA_DIR / "ar").is_dir():
        raise ModelMissing("Modèle Stanza arabe non installé")
    import stanza

    return stanza.Pipeline(
        "ar", dir=str(STANZA_DIR), processors="tokenize,mwt,pos,lemma,depparse",
        package="padt", use_gpu=False, verbose=False, download_method=None,
    )


def normalize_steps(
    text: str, lang: str, *, lower: bool = True, punctuation: bool = True, emojis: bool = True,
    abbreviations: bool = True, mask_numbers: bool = False, stopwords: bool = True,
    custom_stopwords: list[str] | None = None, min_length: int = 0, final: str = "none",
) -> dict:
    """Applique les étapes une par une et garde le résultat de chacune."""
    steps = [{"name": "Texte brut", "text": text}]

    def add(name: str, value: str) -> None:
        steps.append({"name": name, "text": value})

    if abbreviations:
        for short, long in ABBREVIATIONS[lang].items():
            text = re.sub(rf"(?<!\w){re.escape(short)}(?!\w)", long, text)
        add("Abréviations", text)
    if emojis:
        text = re.sub(r"\s+", " ", EMOJI.sub(" ", text)).strip()
        add("Sans emojis", text)
    if mask_numbers:
        text = NUMBER.sub("NUMTOKEN", text)
        add("Nombres masqués", text.replace("NUMTOKEN", "<NUM>"))
    if lower:
        text = text.lower()
        add("Minuscules", text.replace("numtoken", "<NUM>"))
    if punctuation:
        text = re.sub(r"\s+", " ", re.sub(f"[{re.escape(PUNCT)}]", " ", text)).strip()
        add("Sans ponctuation", re.sub("numtoken", "<NUM>", text, flags=re.IGNORECASE))

    tokens = [t.text for t in get_nlp(lang).tokenizer(text) if not t.is_space]
    tokens = ["<NUM>" if t.lower() == "numtoken" else t for t in tokens]
    add("Tokens", " | ".join(tokens))
    if stopwords:
        stops = set(stopwords_for(lang)) | {w.lower() for w in custom_stopwords or []}
        tokens = [t for t in tokens if t.lower() not in stops]
        add("Sans mots vides", " | ".join(tokens))
    if min_length:
        tokens = [t for t in tokens if len(t) > min_length]
        add(f"Tokens de plus de {min_length} caractères", " | ".join(tokens))
    if final == "stem":
        stemmer = SnowballStemmer(NLTK_LANG[lang])
        tokens = [t if t == "<NUM>" else stemmer.stem(t) for t in tokens]
        add("Stemming (Snowball)", " | ".join(tokens))
    elif final == "lemma":
        words = analyze(" ".join("NUMTOKEN" if t == "<NUM>" else t for t in tokens), lang)["tokens"]
        tokens = ["<NUM>" if t["text"] == "NUMTOKEN" else t["lemma"] or t["text"] for t in words]
        add("Lemmatisation", " | ".join(tokens))
    return {"language": lang, "steps": steps, "tokens": tokens}


@Language.component("colon_sentence_boundary")
def colon_sentence_boundary(doc):
    """Règle ajoutée : « : » ou « ; » suivi d'un espace et d'une majuscule termine une phrase."""
    for token, following in zip(doc, doc[1:]):
        if token.text in {":", ";"} and token.whitespace_ and following.text[0].isupper():
            following.is_sent_start = True
    return doc


@lru_cache(maxsize=2)
def get_colon_nlp(lang: str):
    nlp = spacy.load(SPACY_MODELS[lang])
    nlp.add_pipe("colon_sentence_boundary", before="parser")
    return nlp


def special_sentences(text: str, lang: str) -> dict:
    """Les deux règles de segmentation, selon la langue."""
    if lang == "ar":
        return {
            "naive": [s for s in re.split(r"(?<=[.!?؟])\s+", text.strip()) if s],
            "stanza": [s.text for s in get_stanza_ar()(text).sentences],
        }
    get_nlp(lang)  # erreur claire si le modèle manque
    return {"colon": [s.text.strip() for s in get_colon_nlp(lang)(text).sents if s.text.strip()]}


def nltk_analysis(text: str) -> dict:
    """POS et entités avec NLTK. Ces modèles n'existent qu'en anglais."""
    try:
        tagged = [nltk.pos_tag(nltk.word_tokenize(s)) for s in nltk.sent_tokenize(text)]
        trees = [nltk.ne_chunk(t) for t in tagged]
    except LookupError as exc:
        raise ModelMissing("Modèles NLTK absents. Lancer : python scripts/setup_course.py") from exc
    return {
        "tags": [{"text": w, "tag": t, "meaning": spacy.explain(t) or ""} for s in tagged for w, t in s],
        "entities": [
            {"text": " ".join(w for w, _ in node), "label": node.label()}
            for tree in trees for node in tree if isinstance(node, nltk.Tree)
        ],
    }


def compare_tokenizers(text: str, lang: str) -> dict:
    language = NLTK_LANG[lang] if lang != "ar" else "english"
    return special_sentences(text, lang) | {
        "language": lang,
        "details": [
            {"text": t.text, "shape": t.shape_, "is_alpha": t.is_alpha, "is_stop": t.is_stop}
            for t in get_nlp(lang).tokenizer(text) if not t.is_space
        ],
        "nltk": nltk.word_tokenize(text, language=language),
        "spacy": [t.text for t in get_nlp(lang).tokenizer(text) if not t.is_space],
        "nltk_sentences": nltk.sent_tokenize(text, language=language),
        "spacy_sentences": [s.text.strip() for s in get_nlp(lang)(text).sents if s.text.strip()],
    }


def compare_stemmers(text: str, lang: str) -> list[dict]:
    """Porter, Lancaster et WordNet n'existent que pour l'anglais."""
    rows, seen = [], set()
    snowball = SnowballStemmer(NLTK_LANG[lang])
    porter, lancaster, wordnet = PorterStemmer(), LancasterStemmer(), WordNetLemmatizer()
    wn_pos = {"VERB": "v", "AUX": "v", "ADJ": "a", "ADV": "r"}
    for token in analyze(text, lang)["tokens"]:
        word = token["text"].lower()
        if not token["is_alpha"] or word in seen:
            continue
        seen.add(word)
        row = {"word": word, "pos": token["pos"], "snowball": snowball.stem(word), "lemma": token["lemma"]}
        if lang == "en":
            row |= {
                "porter": porter.stem(word), "lancaster": lancaster.stem(word),
                "wordnet": wordnet.lemmatize(word, wn_pos.get(token["pos"], "n")),
            }
        rows.append(row)
    return rows


def analyze(text: str, lang: str) -> dict:
    """Tokens, POS, lemmes, dépendances et entités. ``head`` est l'indice du mot tête."""
    if lang == "ar":
        return _analyze_ar(text)
    doc = get_nlp(lang)(text)
    kept = [t for t in doc if not t.is_space]
    index = {t.i: n for n, t in enumerate(kept)}
    sentence = {t.i: n for n, s in enumerate(doc.sents) for t in s}
    tokens = [
        {
            "text": t.text, "lemma": t.lemma_, "pos": t.pos_, "dep": t.dep_, "shape": t.shape_,
            "is_alpha": t.is_alpha, "is_stop": t.is_stop, "head": index.get(t.head.i, index[t.i]),
            "sentence": sentence[t.i],
        }
        for t in kept
    ]
    return {
        "language": lang, "engine": f"spaCy {SPACY_MODELS[lang]}", "tokens": tokens,
        "entities": [
            {"start": e.start_char, "end": e.end_char, "text": e.text, "label": e.label_} for e in doc.ents
        ],
        "pos_counts": dict(Counter(t["pos"] for t in tokens).most_common()),
        "sentences": [s.text.strip() for s in doc.sents if s.text.strip()],
    }


def _analyze_ar(text: str) -> dict:
    doc = get_stanza_ar()(text)
    tokens = []
    for number, sentence in enumerate(doc.sentences):
        offset = len(tokens)
        for w in sentence.words:
            tokens.append({
                "text": w.text, "lemma": w.lemma, "pos": w.upos, "dep": w.deprel, "shape": "",
                "is_alpha": w.text.isalpha(), "is_stop": w.text in stopwords_for("ar"),
                "head": offset + (w.head - 1 if w.head else w.id - 1), "sentence": number,
            })
    return {
        "language": "ar", "engine": "Stanza UD Arabic-PADT", "tokens": tokens, "entities": [],
        "pos_counts": dict(Counter(t["pos"] for t in tokens).most_common()),
        "sentences": [s.text for s in doc.sentences],
    }


def match(text: str, lang: str, kind: str, phrases: list[str] | None = None) -> dict:
    """Les trois matchers de spaCy."""
    nlp = get_nlp(lang)
    doc = nlp(text)
    if kind == "phrase":
        matcher = PhraseMatcher(nlp.vocab, attr="LOWER")
        matcher.add("EXPRESSION", [nlp.make_doc(p) for p in phrases or [] if p.strip()])
        spans, rule = [doc[s:e] for _, s, e in matcher(doc)], "Expressions de votre liste, sans tenir compte de la casse"
    elif kind == "dependency":
        if lang == "ar":
            raise ValueError("Le DependencyMatcher demande un modèle spaCy avec dépendances (fr ou en)")
        matcher = DependencyMatcher(nlp.vocab)
        matcher.add("SUJET_VERBE", [[
            {"RIGHT_ID": "verbe", "RIGHT_ATTRS": {"POS": "VERB"}},
            {"LEFT_ID": "verbe", "REL_OP": ">", "RIGHT_ID": "sujet", "RIGHT_ATTRS": {"DEP": {"IN": ["nsubj", "nsubj:pass"]}}},
        ]])
        return {
            "rule": "Un verbe et son sujet (relation nsubj)",
            "matches": [{"text": f"{doc[ids[1]].text} → {doc[ids[0]].text}", "start": min(ids), "end": max(ids) + 1}
                        for _, ids in matcher(doc)],
        }
    else:
        matcher = Matcher(nlp.vocab)
        if lang == "ar":  # exemple : formes du verbe « écrire »
            forms = ["كتب", "كتبت", "أكتب", "تكتب", "نكتب", "يكتب", "يكتبون", "كتبنا", "كاتبة"]
            matcher.add("KATABA", [[{"TEXT": {"IN": forms}}]])
            rule = "Formes du verbe كتب (écrire)"
        else:
            order = [{"POS": "ADJ"}, {"POS": "NOUN"}]
            matcher.add("NOM_ADJ", [order, order[::-1]] if lang == "fr" else [order])
            rule = "Un nom et un adjectif côte à côte"
        spans = filter_spans([doc[s:e] for _, s, e in matcher(doc)])
    return {"rule": rule, "matches": [{"text": s.text, "start": s.start, "end": s.end} for s in spans]}


GRAMMAR = nltk.CFG.fromstring("""
S -> NP VP
NP -> Det N | Det N ADJP | Det ADJP N | PN | NP PP
VP -> V NP | V | V NP PP | V PP
PP -> P NP
ADJP -> Adj
Det -> 'une' | 'un' | 'le' | 'la' | 'les' | 'des'
PN -> 'marie' | 'paul' | 'amina'
N -> 'pomme' | 'chat' | 'souris' | 'livre' | 'jardin' | 'banane' | 'fille'
V -> 'mange' | 'lit' | 'dort' | 'regarde'
P -> 'dans' | 'avec' | 'sur'
Adj -> 'rouge' | 'petit' | 'petite' | 'grand' | 'jaune'
""")


def constituency(sentence: str) -> dict:
    """Arbres de constituants avec une petite grammaire écrite à la main."""
    words = re.findall(r"\w+", sentence.lower())
    known = {t for p in GRAMMAR.productions() for t in p.rhs() if isinstance(t, str)}
    if unknown := [w for w in words if w not in known]:
        return {"trees": [], "unknown": unknown, "vocabulary": sorted(known)}

    def as_dict(tree):
        if isinstance(tree, str):
            return {"label": tree, "children": []}
        return {"label": str(tree.label()), "children": [as_dict(c) for c in tree]}

    trees = list(nltk.ChartParser(GRAMMAR).parse(words))[:3]
    return {"trees": [as_dict(t) for t in trees], "unknown": [], "vocabulary": sorted(known)}
