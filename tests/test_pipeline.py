import csv

import numpy as np
import pytest

from byteintent import benchmark
from byteintent.ablation import paired_delta
from byteintent.data import normalize, prepare, read_split, transpose
from byteintent.features import baseline_encoder, features
from byteintent.inference import predict
from byteintent.models import train
from byteintent.transfer import edit


def test_filter_train_only():
    train_rows = [(normalize("  ONE "), "x"), ("two", "y"), ("three", "x")]
    test_rows = [("one", "x"), ("one", "x")]
    texts, y, test, gold, names = prepare(train_rows, test_rows)
    assert texts == ["two", "three"] and test == ["one", "one"]
    assert names == ["x", "y"]
    np.testing.assert_array_equal(y, [1, 0])
    np.testing.assert_array_equal(gold, [0, 0])


def test_bad_cache_is_rejected(tmp_path):
    (tmp_path / "train.csv").write_bytes(b"broken")
    with pytest.raises(ValueError, match="Checksum"):
        read_split(tmp_path, "train")


def test_noise_contract():
    sample = "a bank card 123"
    swapped = transpose(sample)
    assert swapped == transpose(sample) and sorted(swapped) == sorted(sample)
    assert sum(a != b for a, b in zip(sample, swapped)) == 2
    assert transpose("a aa 100") == "a aa 100"
    assert len(edit(sample, "delete")) == len(sample) - 1
    assert len(edit(sample, "repeat")) == len(sample) + 1


@pytest.mark.parametrize("kind", ["trigram", "word"])
def test_no_test_vocabulary_or_idf_updates(kind):
    texts = ["one two", "one"]
    encode, width = baseline_encoder(texts, kind, 10)
    x, idf, _ = features(texts, encode, width)
    orig = idf.copy()
    query, _, _ = features(["zzz", "one"], encode, width, idf)
    np.testing.assert_array_equal(orig, idf)
    assert np.all(query[0] == 0)
    np.testing.assert_allclose(x[1], query[1])
    np.testing.assert_allclose(np.linalg.norm(x, axis=1), 1, atol=1e-6)


def test_augmentation_control():
    x = np.eye(4, dtype=np.float32)
    y = np.array([0, 1, 0, 1])
    settings = dict(hidden=8, seed=7, epochs=3, batch_size=2)
    base = train(x, y, **settings)
    same = train(x, y, alternate=x.copy(), **settings)
    for key in base:
        np.testing.assert_array_equal(base[key], same[key])


def test_metrics_and_paired_interval():
    gold = np.array([0, 0, 1, 1])
    m = benchmark.measure(gold, gold, np.zeros_like(gold), 2)
    assert m["clean_f1"] == 1 and m["swap_f1"] == pytest.approx(1 / 3)
    assert m["flip_rate"] == 0.5
    a = np.array([[True, False, True], [False, True, False]])
    assert paired_delta(a, a, 110) == (0, 0, 0)


def test_offline_pipeline(tmp_path, monkeypatch):
    monkeypatch.setattr(benchmark, "MERGES", (0, 8))
    monkeypatch.setattr(benchmark, "SEEDS", (7,))
    names = ["balance", "cancel", "refund"]
    docs = ["what is my balance", "cancel my card", "refund this payment"]
    gold = np.arange(3)
    benchmark.sweep(docs * 5, np.tile(gold, 5), docs, gold, names, tmp_path, tmp_path)
    with (tmp_path / "runs.csv").open() as f:
        assert len(list(csv.DictReader(f))) == 12
    with np.load(tmp_path / "predictions.npz") as data:
        for model in ("mlp", "softmax"):
            result = predict(tmp_path / f"{model}.npz", docs[0])
            assert "".join(result["pieces"]) == docs[0]
            assert result["predictions"][0]["intent"] == names[data[f"bpe8_{model}_7"][0, 0]]
            assert sum(r["softmax"] for r in result["predictions"]) == pytest.approx(1, abs=2e-6)
