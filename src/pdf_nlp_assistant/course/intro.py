"""Chapitre 1 : un petit ELIZA à base de règles et le module ``re``."""

from __future__ import annotations

import re

# Ce que l'utilisateur dit de lui devient ce que le programme dit de l'utilisateur.
_MIRROR = {
    "je suis": "vous êtes", "je me sens": "vous vous sentez", "j'ai": "vous avez", "moi": "vous",
    "mon": "votre", "ma": "votre", "mes": "vos",
}
_MIRROR_RE = re.compile(r"\b(je suis|je me sens|j'ai|moi|mon|ma|mes)\b", re.IGNORECASE)
# Il faudrait conjuguer un autre verbe : les règles ne savent pas le faire.
_UNKNOWN_RE = re.compile(r"\b(?:je|me|tu|te)\b|\b[jmt]'", re.IGNORECASE)

# (nom de la règle, motif, réponse). La première règle qui correspond gagne.
_RULES = [
    ("quelqu'un dit que…", r"\bmon (\w+) (?:me )?dit que (.+)", "Pourquoi votre {0} dit-il que {1} ?"),
    ("quelqu'un dit que…", r"\bma (\w+) (?:me )?dit que (.+)", "Pourquoi votre {0} dit-elle que {1} ?"),
    ("je me sens…", r"\bje me sens (.+)", "Depuis quand vous sentez-vous {0} ?"),
    ("je suis…", r"\bje suis (.+)", "Depuis quand êtes-vous {0} ?"),
    ("je veux…", r"\bje (?:veux|voudrais) (.+)", "Pourquoi voulez-vous {0} ?"),
    ("j'ai…", r"\bj'ai (.+)", "Pourquoi avez-vous {0} ?"),
    ("famille", r"\b(?:mère|père|sœur|frère|parents|famille)\b", "Parlez-moi de votre famille."),
]
_DEFAULT = "Pouvez-vous m'en dire plus ?"


def _mirror(text: str) -> str:
    return _MIRROR_RE.sub(lambda m: _MIRROR[m[0].lower()], text)


def eliza(message: str) -> dict:
    """Répond en reconnaissant un motif, sans rien comprendre, comme ELIZA (1964-1966)."""
    sentence = message.replace("’", "'").strip()
    for name, pattern, answer in _RULES:
        # [.!?] arrête la capture à la fin de la phrase
        found = re.search(pattern.replace("(.+)", r"([^.!?]+)"), sentence, re.IGNORECASE)
        if found:
            parts = [_mirror(g.strip()) for g in found.groups()]
            if any(_UNKNOWN_RE.search(p) for p in parts):
                break
            return {"answer": answer.format(*parts), "rule": name, "captured": parts}
    return {"answer": _DEFAULT, "rule": None, "captured": []}


PATTERNS = [
    ("Téléphone (exemple du cours)", r"\d{3}-\d{3}-\d{4}"),
    ("Adresse e-mail", r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+"),
    ("Date", r"\b\d{1,2}/\d{1,2}/\d{4}\b"),
    ("Code postal", r"\b\d{5}\b"),
]


def regex_demo(text: str) -> dict:
    """Extrait des formats connus, puis nettoie la ponctuation et les espaces multiples."""
    return {
        "patterns": [{"name": n, "pattern": p, "found": re.findall(p, text)[:50]} for n, p in PATTERNS],
        "clean": re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", text)).strip(),
    }
