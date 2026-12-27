"""Télécharge les données et les modèles de langue du cours (environ 500 Mo).

    python scripts/setup_course.py

Un fichier déjà présent n'est pas téléchargé à nouveau. Avec ``--modeles``, le script ne prend pas
les jeux de données mais ajoute les modèles entraînés du projet : assez pour utiliser l'application.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import shutil
import subprocess
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "DATASETS"
STANZA = ROOT / "storage" / "models" / "stanza"
NLTK = Path(sys.prefix) / "nltk_data"

HF = "https://huggingface.co/datasets"
SPLITS = ("train", "validation", "test")
FILES = {
    **{f"SENTIMENT/imdb/{s}.parquet": f"{HF}/stanfordnlp/imdb/resolve/main/plain_text/{s}-00000-of-00001.parquet"
       for s in ("train", "test")},
    **{f"SENTIMENT/allocine/{s}.parquet": f"{HF}/tblard/allocine/resolve/main/allocine/{s}-00000-of-00001.parquet"
       for s in SPLITS},
    **{f"NER_WIKIANN/{lang}/{s}.parquet": f"{HF}/unimelb-nlp/wikiann/resolve/main/{lang}/{s}-00000-of-00001.parquet"
       for lang in ("fr", "en", "ar") for s in SPLITS},
    "SEQ2SEQ/fra-eng.zip": "https://storage.googleapis.com/download.tensorflow.org/data/fra-eng.zip",
    "GENERATION/verne.txt": "https://www.gutenberg.org/cache/epub/800/pg800.txt",
    "GENERATION/verne_5097.txt": "https://www.gutenberg.org/cache/epub/5097/pg5097.txt",
    "GENERATION/verne_4791.txt": "https://www.gutenberg.org/cache/epub/4791/pg4791.txt",
    "TP1/sms_spam.parquet": f"{HF}/ucirvine/sms_spam/resolve/main/plain_text/train-00000-of-00001.parquet",
    "TP1/cnn_test.parquet": f"{HF}/abisee/cnn_dailymail/resolve/main/3.0.0/test-00000-of-00001.parquet",
    "TP1/drugprot.parquet": f"{HF}/OpenMed/drugprot-parquet/resolve/main/data/train.parquet",
}
TWEETS = (
    "https://datasets-server.huggingface.co/rows?dataset=TNE-AI%2Fcustomer-support-on-twitter-conversation"
    "&config=default&split=train&offset={}&length=100"
)


# modèles entraînés du projet, publiés avec le code
WEIGHTS = ROOT / "storage" / "models" / "course"
WEIGHTS_URL = "https://github.com/IHSANEMEZIANIESTN24-cloud/NLP-ASSIST/releases/download/modeles-v1"
WEIGHTS_SHA256 = {
    "fasttext.kv": "42d3a9725b095a41b308e5fb441af25a79ca0453db8a3a37d21c41f82343134f",
    "generation.pt": "fd1218bf571834271c302f96eef31ad846f5a35abc643879d7a6843841c587b2",
    "ner.pt": "9f91d369154c30555718b37c1fe7a03e572796252b49ead235dbf1d8e5d242a8",
    "sentiment_en.pt": "6eeb2d7d2f755f6eb762dbf16665e1239b847d7f6f17935a61926f6085284c14",
    "sentiment_fr.pt": "526ff28fa77147c78d1236f1c0a42ac23f11015a2042285c35cb3db0c4abbc91",
    "seq2seq.pt": "229a093d127dc35a8646fae54f3ddca7a4aedb5aba1b816178f87166e0abb9f7",
    "spam.joblib": "e4cbe89a9268364adf213bda2626a7d797fb5b60d9f8efaa8989edb0d412e816",
    "vectors.pt": "d2133bc420b02cbcd1b41fea27a9c48d689c4624153c6df5d32640f4318492f2",
}


def download_weights(name: str) -> str:
    target = WEIGHTS / name
    if target.is_file():  # ne remplace jamais un modèle entraîné sur place
        return f"présent     {name}"
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(name + ".part")
    with urllib.request.urlopen(f"{WEIGHTS_URL}/{name}", timeout=60) as source, partial.open("wb") as out:
        shutil.copyfileobj(source, out)
    with partial.open("rb") as file:
        found = hashlib.file_digest(file, "sha256").hexdigest()
    if found != WEIGHTS_SHA256[name]:
        partial.unlink()
        raise OSError("le fichier reçu n'est pas celui attendu")
    partial.replace(target)
    return f"téléchargé  {name}"


def download(name: str, url: str) -> str:
    target = DATA / name
    if target.is_file():
        return f"présent     {name}"
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")  # un téléchargement coupé ne compte pas comme présent
    with urllib.request.urlopen(url, timeout=60) as source, partial.open("wb") as out:
        shutil.copyfileobj(source, out)
    partial.replace(target)
    return f"téléchargé  {name}"


def download_tweets() -> str:
    target = DATA / "TP1" / "tweets_support.json"
    if target.is_file():
        return "présent     TP1/tweets_support.json"
    rows = []
    for offset in range(0, 790_000, 40_000):  # 20 blocs de 100 conversations, répartis dans le corpus
        with urllib.request.urlopen(TWEETS.format(offset), timeout=60) as source:
            rows += [r["row"] for r in json.load(source)["rows"]]
    target.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return "téléchargé  TP1/tweets_support.json"


def main() -> int:
    only_models = "--modeles" in sys.argv[1:]
    failed = []
    with ThreadPoolExecutor(4) as pool:
        if only_models:
            jobs = {name: pool.submit(download_weights, name) for name in WEIGHTS_SHA256}
        else:
            jobs = {name: pool.submit(download, name, url) for name, url in FILES.items()}
        for name, job in jobs.items():
            try:
                print(job.result())
            except OSError as exc:
                failed.append(name)
                print(f"ÉCHEC       {name} : {exc}")
    if not only_models:
        try:
            print(download_tweets())
        except OSError as exc:
            failed.append("tweets")
            print(f"ÉCHEC       TP1/tweets_support.json : {exc}")

    import nltk

    for package in (
        "punkt_tab", "wordnet", "omw-1.4", "stopwords", "averaged_perceptron_tagger_eng", "maxent_ne_chunker_tab", "words",
    ):
        if not nltk.download(package, download_dir=str(NLTK), quiet=True):
            failed.append(package)
    for model in ("fr_core_news_sm", "en_core_web_sm"):
        if importlib.util.find_spec(model) is None:
            command = [sys.executable, "-m", "spacy", "download", model]
            if subprocess.run(command, check=False).returncode:
                failed.append(model)
    if not (STANZA / "ar").is_dir():
        import stanza

        stanza.download("ar", model_dir=str(STANZA), package="padt", processors="tokenize,mwt,pos,lemma,depparse")

    print("Échecs : " + ", ".join(failed) if failed else "Tout est prêt.")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
