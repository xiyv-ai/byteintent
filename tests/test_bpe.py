"""Cross-check the incremental trainer against a small full-rescan reference."""

import json
import random
from collections import Counter
from itertools import pairwise

import pytest

from byteintent.bpe import BPE


def naive_rules(texts, limit):
    # These test documents are single words, so no pretokenizer is required.
    words = [[bytes([b]) for b in text.encode()] for text in texts]
    ids = {bytes([b]): b for b in range(256)}
    rules = []
    for _ in range(limit):
        counts = Counter(pair for word in words for pair in pairwise(word))
        if not counts:
            break
        best = max(counts, key=lambda p: (counts[p], p))
        rules.append(tuple(ids[x] for x in best))
        symbol = b"".join(best)
        ids[symbol] = len(ids)
        for word in words:
            i = 0
            while i + 1 < len(word):
                if tuple(word[i : i + 2]) == best:
                    word[i : i + 2] = [symbol]
                i += 1
    return tuple(rules)


def test_incremental_training_matches_full_rescan():
    rng = random.Random(17)
    docs = ["aaaaa"] * 7 + ["ab", "ba", "cd", "dc", "转账", "转出"]
    docs += ["".join(rng.choices("abcde", k=rng.randrange(2, 15))) for _ in range(100)]
    fitted = BPE.train(iter(docs), 100)
    assert fitted.merges == naive_rules(docs, 100)
    assert fitted.to_dict() == BPE.train(reversed(docs), 100).to_dict()


def test_ties_prefixes_and_non_overlapping_merges():
    assert BPE.train(["ab", "ba"], 1).merges == ((98, 97),)
    assert BPE.train(["aaaaa"], 1).encode("aaaaa") == [256, 256, 97]
    docs = ["abc ab", "def", "abc", "abba"]
    full = BPE.train(docs, 100)
    for n in range(12):
        assert full.prefix(n).to_dict() == BPE.train(docs, n).to_dict()
    assert full.prefix(0).encode("🙂") == list("🙂".encode())


def test_longest_special_literal_boundary_and_round_trip():
    model = BPE.train(["aa.*+bb", "aa.*bb"], 80, special_tokens=[".*", ".*+"])
    assert model.vocab_size == 260
    assert model.encode("aa.*+bb") == [259, 257, 258]
    assert model.encode(".*.*+") == [256, 257]
    loaded = BPE.from_dict(json.loads(json.dumps(model.to_dict())))
    for text in ["", "🚲 你好\t café\n", ".*+.*", "it's 10:00  ", "💸\x00a"]:
        assert loaded.encode(text) == model.encode(text)
        assert loaded.decode(iter(model.encode(text))) == text


def test_pretoken_and_document_boundaries():
    assert BPE.train(["a", "b", "a1!"], 5).vocab_size == 256
    assert BPE.train([], 0).encode("") == []


def test_invalid_inputs():
    for specials in [[""], ["x", "x"], "token"]:
        with pytest.raises(ValueError):
            BPE.train([], 0, specials)
    with pytest.raises(ValueError):
        BPE.from_dict({"special_tokens": [], "merges": [[256, 0]]})
    with pytest.raises(ValueError):
        BPE.train([], -1)
    with pytest.raises(ValueError):
        BPE.train([], 1).decode([-1])
