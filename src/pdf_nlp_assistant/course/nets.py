"""Architectures des réseaux de neurones, en PyTorch."""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

PAD, UNK, BOS, EOS = 0, 1, 2, 3
TAGS = ["O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"]


class TextCNN(nn.Module):
    """Embedding → convolutions de hauteur 2, 3, 4 → 1-max pooling → Dense."""

    def __init__(self, vocab: int, emb: int = 128, filters: int = 100, sizes=(2, 3, 4), dropout: float = 0.5):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=PAD)
        self.convs = nn.ModuleList(nn.Conv1d(emb, filters, s) for s in sizes)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(filters * len(sizes), 1)
        self.min_len = max(sizes)

    def forward(self, x, lengths=None):
        if x.size(1) < self.min_len:
            x = F.pad(x, (0, self.min_len - x.size(1)))
        h = self.drop(self.emb(x)).transpose(1, 2)
        pooled = [F.relu(conv(h)).amax(dim=2) for conv in self.convs]
        return self.out(self.drop(torch.cat(pooled, dim=1))).squeeze(1)


class RNNClassifier(nn.Module):
    """Embedding → SimpleRNN / LSTM / GRU → Dropout → Dense.

    ``mask=False`` reproduit l'ancien bug : le réseau lit les zéros du padding
    après le texte et oublie ce qu'il a lu.
    """

    def __init__(self, vocab: int, kind: str = "lstm", emb: int = 128, hidden: int = 128,
                 dropout: float = 0.5, mask: bool = True):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=PAD)
        self.rnn = {"rnn": nn.RNN, "lstm": nn.LSTM, "gru": nn.GRU}[kind](emb, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, 1)
        self.mask = mask

    def forward(self, x, lengths):
        h = self.drop(self.emb(x))
        if self.mask:
            h = pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, state = self.rnn(h)
        last = state[0] if isinstance(state, tuple) else state
        return self.out(self.drop(last[-1])).squeeze(1)


class CRF(nn.Module):
    """Choisit la meilleure suite d'étiquettes, en interdisant les suites BIO impossibles."""

    def __init__(self, tags: list[str]):
        super().__init__()
        n = len(tags)
        self.trans = nn.Parameter(torch.zeros(n, n))  # trans[i, j] : score de i → j
        self.start = nn.Parameter(torch.zeros(n))
        self.end = nn.Parameter(torch.zeros(n))
        bad = torch.zeros(n, n, dtype=torch.bool)
        for i, a in enumerate(tags):
            for j, b in enumerate(tags):
                bad[i, j] = b.startswith("I-") and a[2:] != b[2:]
        self.register_buffer("bad", bad)
        self.register_buffer("bad_start", torch.tensor([t.startswith("I-") for t in tags]))

    def scores(self):
        return self.trans.masked_fill(self.bad, -1e4), self.start.masked_fill(self.bad_start, -1e4)

    def loss(self, emissions, tags, mask):
        """-log P(tags | phrase), moyenne sur le lot."""
        trans, start = self.scores()
        rows = torch.arange(len(tags), device=tags.device)
        gold = start[tags[:, 0]] + emissions[rows, 0, tags[:, 0]]
        alpha = start + emissions[:, 0]
        for t in range(1, tags.size(1)):
            m = mask[:, t]
            step = trans[tags[:, t - 1], tags[:, t]] + emissions[rows, t, tags[:, t]]
            gold = gold + step * m
            nxt = torch.logsumexp(alpha.unsqueeze(2) + trans, dim=1) + emissions[:, t]
            alpha = torch.where(m.unsqueeze(1), nxt, alpha)
        last = tags[rows, mask.sum(1) - 1]
        return (torch.logsumexp(alpha + self.end, dim=1) - gold - self.end[last]).mean()

    @torch.no_grad()
    def decode(self, emissions, mask) -> list[list[int]]:
        """Algorithme de Viterbi."""
        trans, start = self.scores()
        score, history = start + emissions[:, 0], []
        for t in range(1, emissions.size(1)):
            best, index = (score.unsqueeze(2) + trans).max(dim=1)
            score = torch.where(mask[:, t].unsqueeze(1), best + emissions[:, t], score)
            history.append(index)
        last = (score + self.end).argmax(1).tolist()
        history = [h.cpu() for h in history]
        paths = []
        for b, length in enumerate(mask.sum(1).tolist()):
            path = [last[b]]
            for t in range(length - 2, -1, -1):
                path.append(int(history[t][b, path[-1]]))
            paths.append(path[::-1])
        return paths


class BiLSTMTagger(nn.Module):
    """Mots + caractères → Bi-LSTM → scores par étiquette → CRF (facultatif)."""

    def __init__(self, vocab: int, chars: int, tags: list[str] = TAGS, emb: int = 128, char_emb: int = 32,
                 char_filters: int = 64, hidden: int = 160, dropout: float = 0.5, crf: bool = True):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb, padding_idx=PAD)
        self.char_emb = nn.Embedding(chars, char_emb, padding_idx=PAD)
        self.char_conv = nn.Conv1d(char_emb, char_filters, 3, padding=1)
        self.lstm = nn.LSTM(emb + char_filters, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(2 * hidden, len(tags))
        self.crf = CRF(tags) if crf else None

    def emissions(self, words, chars, lengths):
        b, t, c = chars.shape
        h = self.char_emb(chars.reshape(b * t, c)).transpose(1, 2)
        h = F.relu(self.char_conv(h)).amax(dim=2).reshape(b, t, -1)
        h = self.drop(torch.cat([self.emb(words), h], dim=2))
        packed = pack_padded_sequence(h, lengths.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = pad_packed_sequence(self.lstm(packed)[0], batch_first=True, total_length=t)
        return self.out(self.drop(h))

    def loss(self, words, chars, lengths, tags):
        em, mask = self.emissions(words, chars, lengths), words != PAD
        if self.crf:
            return self.crf.loss(em, tags, mask)
        return F.cross_entropy(em[mask], tags[mask])

    @torch.no_grad()
    def predict(self, words, chars, lengths) -> list[list[int]]:
        em, mask = self.emissions(words, chars, lengths), words != PAD
        if self.crf:
            return self.crf.decode(em, mask)
        return [row[:n] for row, n in zip(em.argmax(2).tolist(), lengths.tolist())]


class LanguageModel(nn.Module):
    """Génération : Embedding → LSTM → Dropout → Dense (softmax sur le vocabulaire)."""

    def __init__(self, vocab: int, emb: int = 256, hidden: int = 256, dropout: float = 0.5):
        super().__init__()
        self.emb = nn.Embedding(vocab, emb)
        self.lstm = nn.LSTM(emb, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, vocab)

    def forward(self, x, state=None):
        h, state = self.lstm(self.drop(self.emb(x)), state)
        return self.out(self.drop(h)), state


class Seq2Seq(nn.Module):
    """Encodeur LSTM → vecteur de contexte → décodeur LSTM, sans attention."""

    def __init__(self, src_vocab: int, tgt_vocab: int, emb: int = 256, hidden: int = 512, dropout: float = 0.3):
        super().__init__()
        self.src_emb = nn.Embedding(src_vocab, emb, padding_idx=PAD)
        self.tgt_emb = nn.Embedding(tgt_vocab, emb, padding_idx=PAD)
        self.encoder = nn.LSTM(emb, hidden, batch_first=True)
        self.decoder = nn.LSTM(emb, hidden, batch_first=True)
        self.drop = nn.Dropout(dropout)
        self.out = nn.Linear(hidden, tgt_vocab)

    def encode(self, src, lengths):
        packed = pack_padded_sequence(self.drop(self.src_emb(src)), lengths.cpu(), batch_first=True, enforce_sorted=False)
        return self.encoder(packed)[1]

    def forward(self, src, lengths, tgt_in):
        h, _ = self.decoder(self.drop(self.tgt_emb(tgt_in)), self.encode(src, lengths))
        return self.out(self.drop(h))

    @torch.no_grad()
    def translate(self, src, lengths, max_len: int = 20) -> list[list[int]]:
        state = self.encode(src, lengths)
        token = torch.full((len(src), 1), BOS, device=src.device)
        rows = []
        for _ in range(max_len):
            h, state = self.decoder(self.tgt_emb(token), state)
            token = self.out(h).argmax(2)
            rows.append(token)
        result = []
        for row in torch.cat(rows, dim=1).tolist():
            result.append(row[: row.index(EOS)] if EOS in row else row)
        return result
