"""Exemples chiffrés du cours : les réponses attendues viennent des diapositives."""

import math

import pytest
import torch

from pdf_nlp_assistant.course import infer, intro, prep, vectors
from pdf_nlp_assistant.course.nets import CRF, PAD, TAGS, RNNClassifier
from pdf_nlp_assistant.course.train import pad, sentiment_ids, spans

needs = lambda name: pytest.mark.skipif(not infer.status()[name], reason=f"modèle {name} non entraîné")


# Chapitre 1
def test_eliza_gives_the_answer_of_the_course():
    assert intro.eliza("Mon ami dit que je suis triste.")["answer"] == "Pourquoi votre ami dit-il que vous êtes triste ?"
    assert intro.eliza("Je suis fatigué parce que j’ai trop de travail !")["answer"] == \
        "Depuis quand êtes-vous fatigué parce que vous avez trop de travail ?"


@pytest.mark.parametrize("message", ["Bonjour", "Ma mère dit que je mange trop", "Mon ami dit que tu m'aimes"])
def test_eliza_does_not_invent_a_conjugation(message):
    assert intro.eliza(message) == {"answer": "Pouvez-vous m'en dire plus ?", "rule": None, "captured": []}


def test_regex_finds_the_formats_of_the_course():
    out = intro.regex_demo("Tél. 123-456-7890,  mail a.b@site.com, le 15/01/2027 à 62000 Nador !")
    assert [p["found"] for p in out["patterns"]] == [["123-456-7890"], ["a.b@site.com"], ["15/01/2027"], ["62000"]]
    assert out["clean"] == "Tél 123 456 7890 mail a b site com le 15 01 2027 à 62000 Nador"


def test_typographic_apostrophe_is_read_like_a_straight_one():
    from pdf_nlp_assistant.api.course import TextIn

    text = "L’ami d’Ali n’aime pas l’école."
    body = TextIn(text=text, lang="fr")
    assert len(body.text) == len(text)
    assert [t["pos"] for t in prep.analyze(body.text, "fr")["tokens"]][:4] == ["DET", "NOUN", "ADP", "PROPN"]


# Chapitre 2
def test_tokenizers_split_units_differently():
    out = prep.compare_tokenizers("A 5km NYC cab ride costs $10.30", "en")
    assert out["nltk"] == ["A", "5km", "NYC", "cab", "ride", "costs", "$", "10.30"]
    assert out["spacy"] == ["A", "5", "km", "NYC", "cab", "ride", "costs", "$", "10.30"]


def test_normalization_keeps_every_step():
    out = prep.normalize_steps("Dr. Martin a 3 pommes 🍎 !", "fr", mask_numbers=True, final="lemma")
    assert out["tokens"] == ["docteur", "martin", "<NUM>", "pomme"]
    assert [s["name"] for s in out["steps"]][:3] == ["Texte brut", "Abréviations", "Sans emojis"]


def test_min_length_matches_tp1():
    tokens = prep.normalize_steps("the big elephant ran home", "en", stopwords=False, min_length=3)["tokens"]
    assert tokens == ["elephant", "home"]


def test_stemming_versus_lemmatization():
    rows = {r["word"]: r for r in prep.compare_stemmers("The mice were running easily", "en")}
    assert (rows["easily"]["porter"], rows["running"]["porter"]) == ("easili", "run")
    assert (rows["mice"]["wordnet"], rows["were"]["wordnet"]) == ("mouse", "be")


def test_colon_ends_a_sentence():
    text = "She loves math: He prefers physics. They both enjoy science."
    assert prep.special_sentences(text, "en")["colon"] == [
        "She loves math:", "He prefers physics.", "They both enjoy science."]
    assert len(prep.special_sentences("Buy this: milk and eggs.", "en")["colon"]) == 1


def test_arabic_abbreviation_is_not_a_boundary():
    out = prep.special_sentences("ولد عمر بن الخطاب رضي الله عنه عام 583م. توفي في 644م. كان ثاني الخلفاء الراشدين.", "ar")
    assert len(out["naive"]) == 3 and len(out["stanza"]) == 2


def test_token_attributes():
    rows = {t["text"]: t for t in prep.compare_tokenizers("We're moving to L.A. now", "en")["details"]}
    assert rows["We"]["shape"] == "Xx" and rows["moving"]["is_alpha"] and not rows["L.A."]["is_alpha"]
    assert rows["to"]["is_stop"] and not rows["moving"]["is_stop"]


def test_nltk_pos_and_entities():
    out = prep.nltk_analysis("Apple was founded by Steve Jobs in Cupertino in 1976.")
    assert out["tags"][1]["tag"] == "VBD"
    assert {"text": "Cupertino", "label": "GPE"} in out["entities"]


def test_constituents_of_course_sentence():
    tree = prep.constituency("Marie mange une pomme")["trees"][0]
    assert (tree["label"], [c["label"] for c in tree["children"]]) == ("S", ["NP", "VP"])
    assert prep.constituency("Marie code")["unknown"] == ["code"]


def test_dependencies_of_course_sentence():
    tokens = prep.analyze("Marie mange une pomme.", "fr")["tokens"]
    by_word = {t["text"]: t for t in tokens}
    assert tokens[by_word["Marie"]["head"]]["text"] == "mange"
    assert tokens[by_word["une"]["head"]]["text"] == "pomme"


def test_arabic_matcher_from_course():
    out = prep.match("أنا أكتب رسالة. هو كتب رسالة أمس.", "ar", "token")
    assert [m["text"] for m in out["matches"]] == ["أكتب", "كتب"]


# Chapitre 3
def test_bag_of_words_equals_sklearn():
    vocab, matrix = vectors.bag_of_words(vectors.COURSE_CORPUS)
    assert len(vocab) == 14
    assert matrix[0][vocab.index("pomme")] == 1 and matrix[4][vocab.index("pomme")] == 0
    assert (vocab, matrix) == vectors.sklearn_matrix(vectors.COURSE_CORPUS, "count")


def test_ngrams():
    tokens = vectors.tokenize("Le chat mange une souris")
    assert vectors.ngrams(tokens, 2) == ["le chat", "chat mange", "mange une", "une souris"]
    assert len(vectors.ngrams(tokens, 3)) == 3


def test_term_frequency():
    tf = vectors.term_frequency("Le chat dort. Le chat mange. Le chien dort.")
    assert tf["le"]["raw"] == 3 and tf["le"]["normalized"] == pytest.approx(3 / 9)
    assert tf["le"]["log"] == pytest.approx(1.48, abs=0.01) and tf["chat"]["log"] == pytest.approx(1.30, abs=0.01)


def test_idf():
    vocab, idf, _ = vectors.tfidf_manual(["réseaux neurones images", "algorithmes", "réseaux images convolutifs"])
    assert idf[vocab.index("réseaux")] == pytest.approx(0.176, abs=1e-3)
    assert idf[vocab.index("neurones")] == pytest.approx(0.477, abs=1e-3)


def test_word2vec_numeric_examples():
    cbow = vectors.word2vec_step("cbow", 1)
    assert cbow["hidden"] == pytest.approx([0.15, 0.10])
    assert cbow["scores"] == pytest.approx([0.015, 0.010, 0.040])
    assert cbow["z"] == pytest.approx(3.066, abs=1e-3)
    assert cbow["probs"] == pytest.approx([0.331, 0.329, 0.340], abs=1e-3)
    skip = vectors.word2vec_step("skipgram", 1)
    assert skip["hidden"] == pytest.approx([0.0, 0.2]) and skip["targets"] == [0, 2]
    assert skip["scores"] == pytest.approx([0.0, 0.04, 0.02])
    assert skip["probs"] == pytest.approx([0.327, 0.340, 0.333], abs=1e-3)


def test_glove_cooccurrence_from_course():
    sentence = ["un", "réseau", "neuronal", "artificiel", "est", "un", "système", "informatique"]
    vocab, x = vectors.cooccurrence([sentence])
    row = x[vocab.index("un")]
    assert row.sum() == 6 and row[vocab.index("réseau")] == 1
    assert (x == x.T).all()
    p = vectors.cooccurrence_probabilities(x)
    assert p[vocab.index("réseau"), vocab.index("un")] == pytest.approx(1 / 3)
    assert p[vocab.index("un"), vocab.index("réseau")] == pytest.approx(1 / 6)


def test_glove_loss_decreases():
    _, _, losses = vectors.train_glove([vectors.tokenize(s) for s in vectors.COURSE_CORPUS], epochs=30)
    assert losses[-1] < losses[0] / 2


def test_only_fasttext_handles_unknown_words():
    for algo, known in (("skipgram", False), ("glove", False), ("fasttext", True)):
        lookup = vectors.train_embeddings(vectors.COURSE_CORPUS, algo, epochs=5)[2]
        assert (lookup("pommes") is not None) is known


def test_cosine():
    assert vectors.cosine([1, 2], [2, 4]) == pytest.approx(1)
    assert vectors.cosine([1, 0], [0, 1]) == 0
    assert vectors.cosine([1, 0], [-1, 0]) == -1


# Chapitre 4
def test_bio_spans():
    assert spans(["B-LOC", "I-LOC", "I-LOC", "O", "B-LOC", "B-LOC"]) == {(0, 3, "LOC"), (4, 5, "LOC"), (5, 6, "LOC")}


def test_crf_fixes_impossible_sequence():
    """Sans CRF : O I-LOC I-LOC. Avec CRF : O B-LOC I-LOC."""
    scores = torch.zeros(1, 3, len(TAGS))
    scores[0, 0, TAGS.index("O")] = 5
    scores[0, 1:, TAGS.index("I-LOC")] = 5
    scores[0, 1, TAGS.index("B-LOC")] = 4
    assert [TAGS[i] for i in scores[0].argmax(1)] == ["O", "I-LOC", "I-LOC"]
    path = CRF(TAGS).decode(scores, torch.ones(1, 3, dtype=torch.bool))[0]
    assert [TAGS[i] for i in path] == ["O", "B-LOC", "I-LOC"]


def test_crf_loss_is_a_probability():
    """La somme des probabilités de toutes les suites de longueur 2 vaut 1."""
    crf, scores = CRF(TAGS), torch.randn(1, 2, len(TAGS))
    mask = torch.ones(1, 2, dtype=torch.bool)
    total = sum(math.exp(-crf.loss(scores, torch.tensor([[i, j]]), mask).item())
                for i in range(len(TAGS)) for j in range(len(TAGS)))
    assert total == pytest.approx(1, abs=1e-3)


def test_masked_lstm_ignores_padding():
    model = RNNClassifier(50).eval()
    x, lengths = pad([[5, 6, 7]])
    longer = torch.cat([x, torch.full((1, 200), PAD)], dim=1)
    assert model(x, lengths).item() == pytest.approx(model(longer, lengths).item(), abs=1e-6)


def test_sentiment_keeps_end_of_long_text():
    assert len(sentiment_ids(["a"] * 999 + ["fin"], {"a": 2, "fin": 3})) == 300
    assert sentiment_ids(["a"] * 999 + ["fin"], {"a": 2, "fin": 3})[-1] == 3


@needs("sentiment_fr")
def test_french_sentiment():
    good = infer.sentiment("Un film magnifique, des acteurs excellents, j'ai adoré.", "fr")["models"]
    bad = infer.sentiment("Quel navet, un film nul et ennuyeux à éviter.", "fr")["models"]
    assert all(good[k] > 0.5 > bad[k] for k in ("cnn", "lstm", "gru"))


@needs("sentiment_en")
def test_legacy_sentiment_service_uses_course_models():
    from pdf_nlp_assistant.services.rnn_sentiment_service import predict_sentiment

    assert predict_sentiment("A wonderful film, excellent acting, I loved it.")["sentiment"] == "positive"
    assert predict_sentiment("Terrible movie, boring and a complete waste of time.")["sentiment"] == "negative"


@needs("ner")
def test_ner_never_returns_impossible_tags():
    for s in infer.ner("Emmanuel Macron est né à Amiens. Le Maroc a gagné contre la France.")["sentences"]:
        tags = s["bilstm_crf"]
        assert all(t[0] != "I" or (i and tags[i - 1][2:] == t[2:]) for i, t in enumerate(tags))


@needs("seq2seq")
def test_short_translation():
    assert "suis" in infer.translate("I am your father.")[0]["fr"]


@needs("spam")
def test_spam():
    assert infer.spam("You have won a free prize! Call now to claim")["spam"]
    assert not infer.spam("Are we still meeting for lunch tomorrow?")["spam"]


# API
@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from pdf_nlp_assistant.api.app import create_app

    return TestClient(create_app())


def test_api_extracts_pdf_without_keeping_it(client):
    from io import BytesIO

    from reportlab.pdfgen.canvas import Canvas

    buffer = BytesIO()
    canvas = Canvas(buffer)
    canvas.drawString(72, 720, "Le chat mange une souris dans le jardin.")
    canvas.save()
    body = client.post("/api/course/extract", files={"file": ("test.pdf", buffer.getvalue())}).json()
    assert "chat mange une souris" in body["text"] and body["language"] == "fr" and not body["scanned"]


def test_api_errors_are_readable(client):
    assert client.post("/api/course/extract", files={"file": ("a.pdf", b"bonjour")}).status_code == 415
    assert client.post("/api/course/extract", files={"file": ("a.pdf", b"%PDF-1.4 casse")}).status_code == 422
    refused = client.post("/api/course/sentiment", json={"text": "هذا فيلم رائع", "lang": "ar"})
    assert refused.status_code == 422 and "français" in refused.json()["detail"]


def test_api_vectorizes(client):
    body = client.post("/api/course/bow", json={"docs": vectors.COURSE_CORPUS, "n_min": 2, "n_max": 2}).json()
    assert "une pomme" in body["vocab"]


def test_arabic_reading_order():
    assert prep.arabic_order_score("المملكة المغربية") > 0
    assert prep.arabic_order_score("ةكلمملا ةيبرغملا") < 0


def test_api_keeps_arabic_fixture_readable(client):
    with open("tests/fixtures/pdfs/arabic_rtl.pdf", "rb") as pdf:
        body = client.post("/api/course/extract", files={"file": ("ar.pdf", pdf, "application/pdf")}).json()
    assert "مرحبا بالعالم" in body["text"]
    assert body["language"] == "ar"


# ------------------------------------------------------------- résultats publiés
def _published():
    return infer.results()


def test_every_model_has_train_and_test_results():
    r = _published()
    for lang in ("fr", "en"):
        data = r[f"sentiment_{lang}"]
        for m in data["models"].values():
            assert sum(map(sum, m["train"]["confusion"])) == data["train"]
            assert sum(map(sum, m["test"]["confusion"])) == data["test"]
            assert m["test_accuracy"] == m["test"]["accuracy"]
    for m in r["spam"]["models"].values():
        assert sum(map(sum, m["train"]["confusion"])) == r["spam"]["train"]
        assert sum(map(sum, m["confusion"])) == r["spam"]["test"]
    for m in r["ner"]["models"].values():
        assert len(m["confusion"]) == len(m["train"]["confusion"]) == len(r["ner"]["tags"])
    for name, key in (("seq2seq", "bleu"), ("generation", "perplexity")):
        for m in r[name]["models"].values():
            assert {key} <= m["train"].keys() & m["test"].keys()


def test_kept_epoch_is_the_best_on_validation():
    r = _published()
    for name, key, best in (("sentiment_fr", "val_accuracy", max), ("sentiment_en", "val_accuracy", max), ("ner", "val_f1", max),
                            ("seq2seq", "val_bleu", max), ("generation", "val_loss", min)):
        for m in r[name]["models"].values():
            assert m["curve"][m["best_epoch"] - 1][key] == best(p[key] for p in m["curve"])


def test_every_use_case_describes_its_data_and_reading():
    r = _published()
    for name, comment in r["commentaires"].items():
        assert r[name]["preparation"] and r[name]["settings"]
        assert comment["use"] and comment["reading"]
    assert set(r["commentaires"]) == set(r) - {"commentaires"}
