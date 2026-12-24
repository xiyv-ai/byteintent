"""Deterministic byte-pair encoding with a shared training path for vocabulary sweeps."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from functools import lru_cache
from itertools import pairwise
from operator import index

import regex

_PRETOKEN = regex.compile(
    r"'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"
)
_BYTES = tuple(bytes([i]) for i in range(256))
Pair = tuple[int, int]


def _merge(word: tuple[int, ...], pair: Pair, new_id: int) -> tuple[int, ...]:
    """Apply one rule left to right, consuming both symbols at a match."""
    out = []
    i = 0
    while i < len(word):
        if word[i] == pair[0] and i + 1 < len(word) and word[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return tuple(out)


class BPE:
    """IDs are raw bytes, then reserved strings, then learned merges in rank order."""

    def __init__(self, special_tokens: Iterable[str] = (), merges: Iterable[Pair] = ()):
        if isinstance(special_tokens, str):
            raise ValueError("Pass special tokens as a sequence of strings")
        self.special_tokens = tuple(special_tokens)
        if any(not isinstance(t, str) or not t for t in self.special_tokens):
            raise ValueError("Special tokens must be nonempty strings")
        if len(set(self.special_tokens)) != len(self.special_tokens):
            raise ValueError("Special tokens must be unique")
        self._reserved = {t: 256 + i for i, t in enumerate(self.special_tokens)}
        ordered = sorted(self.special_tokens, key=len, reverse=True)
        self._splitter = (
            re.compile("(" + "|".join(map(re.escape, ordered)) + ")") if ordered else None
        )
        vocab = list(_BYTES) + [t.encode("utf-8") for t in self.special_tokens]
        self._ranks: dict[Pair, int] = {}
        for a, b in merges:
            for part in (a, b):
                if (
                    type(part) is not int
                    or not 0 <= part < len(vocab)
                    or 256 <= part < 256 + len(ordered)
                ):
                    raise ValueError("Merge references an invalid, reserved or future token")
            if (a, b) in self._ranks:
                raise ValueError("Duplicate merge rule")
            self._ranks[a, b] = len(vocab)
            vocab.append(vocab[a] + vocab[b])
        self._vocab = tuple(vocab)
        self.merges = tuple(self._ranks)
        self._cached_encode = lru_cache(maxsize=32768)(self._encode_word)

    @property
    def vocab_size(self) -> int:
        return len(self._vocab)

    def _pieces(self, text: str) -> Iterator[str]:
        segments = self._splitter.split(text) if self._splitter else [text]
        for i, segment in enumerate(segments):
            if i % 2:
                yield segment
            else:
                for match in _PRETOKEN.finditer(segment):
                    yield match.group()

    @classmethod
    def train(cls, texts: Iterable[str], n_merges: int, special_tokens: Iterable[str] = ()) -> BPE:
        """Fit on independent documents. A pair never crosses a pretoken boundary."""
        if n_merges < 0:
            raise ValueError("n_merges must be nonnegative")
        base = cls(special_tokens)
        vocab = list(base._vocab)
        frequencies = Counter(
            piece for text in texts for piece in base._pieces(text) if piece not in base._reserved
        )
        words = [tuple(piece.encode("utf-8")) for piece in frequencies]
        weights = list(frequencies.values())
        counts: Counter[Pair] = Counter()
        locations: dict[Pair, set[int]] = defaultdict(set)

        def update(row: int, direction: int) -> None:
            # Repeated pairs count repeatedly, but each row is indexed only once.
            for pair, occurrences in Counter(pairwise(words[row])).items():
                counts[pair] += direction * weights[row] * occurrences
                if direction > 0:
                    locations[pair].add(row)
                else:
                    locations[pair].remove(row)
                    if counts[pair] == 0:
                        del counts[pair], locations[pair]

        for row in range(len(words)):
            update(row, 1)

        rules = []
        for _ in range(n_merges):
            if not counts:
                break
            # Break frequency ties by raw symbol bytes, independent of discovery order.
            best = max(counts, key=lambda p: (counts[p], vocab[p[0]], vocab[p[1]]))
            for row in tuple(locations[best]):
                update(row, -1)
                words[row] = _merge(words[row], best, len(vocab))
                update(row, 1)
            vocab.append(vocab[best[0]] + vocab[best[1]])
            rules.append(best)
        return cls(base.special_tokens, rules)

    def _encode_word(self, piece: str) -> tuple[int, ...]:
        if piece in self._reserved:
            return (self._reserved[piece],)
        word = tuple(piece.encode("utf-8"))
        while len(word) > 1:
            pair = min(pairwise(word), key=lambda p: self._ranks.get(p, self.vocab_size))
            if pair not in self._ranks:
                break
            word = _merge(word, pair, self._ranks[pair])
        return word

    def encode(self, text: str) -> list[int]:
        return [token for piece in self._pieces(text) for token in self._cached_encode(piece)]

    def decode(self, ids: Iterable[int]) -> str:
        """Reassemble bytes before decoding, even if an ID divides a Unicode character."""
        data = bytearray()
        for item in ids:
            token = index(item)
            if not 0 <= token < self.vocab_size:
                raise ValueError(f"Unknown token ID {token}")
            data.extend(self._vocab[token])
        return data.decode("utf-8", errors="replace")

    def prefix(self, n_merges: int) -> BPE:
        """Reuse the first n rules, or all rules if training exhausted the corpus."""
        if n_merges < 0:
            raise ValueError("n_merges must be nonnegative")
        return type(self)(self.special_tokens, self.merges[:n_merges])

    def to_dict(self) -> dict:
        return {
            "special_tokens": list(self.special_tokens),
            "merges": [list(p) for p in self.merges],
        }

    @classmethod
    def from_dict(cls, obj: dict) -> BPE:
        return cls(obj["special_tokens"], obj["merges"])
