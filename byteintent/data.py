"""Pinned BANKING77 data, input normalization and the paired stress test."""

import csv
import hashlib
import io
from pathlib import Path
from urllib.request import urlopen

import numpy as np

REVISION = "57ec275d8078af65b7731c2a98be812d844a6d6b"
BASE = (
    f"https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/{REVISION}/banking_data"
)
HASHES = {
    "train": "b06e26ac675513959a63135f11b94ea7786ed02da65db93a5650d8838cbc664b",
    "test": "d12d6e3bc4c3103966ae786dc435913c0c563dfa328f5a3646d0e62cfeeb474d",
}


def normalize(text):
    return text.lower().strip()


def read_split(root, split):
    path = Path(root) / f"{split}.csv"
    if path.exists():
        raw = path.read_bytes()
    else:
        with urlopen(f"{BASE}/{split}.csv", timeout=45) as response:
            raw = response.read()
    if hashlib.sha256(raw).hexdigest() != HASHES[split]:
        raise ValueError(f"Checksum mismatch for {path}. Check the file against {BASE}.")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    rows = csv.DictReader(io.StringIO(raw.decode("utf-8"), newline=""))
    return [(normalize(r["text"]), r["category"]) for r in rows]


def prepare(train_rows, test_rows):
    # Keep every official test row. Remove normalized matches from training only.
    blocked = {text for text, _ in test_rows}
    train_rows = [(t, y) for t, y in train_rows if t not in blocked]
    names = sorted({y for _, y in train_rows})
    labels = {name: i for i, name in enumerate(names)}

    def unpack(rows):
        return [t for t, _ in rows], np.array([labels[y] for _, y in rows])

    return *unpack(train_rows), *unpack(test_rows), names


def transpose(text):
    """Swap one unequal adjacent pair of ASCII letters, if available."""
    choices = [
        i
        for i, (a, b) in enumerate(zip(text, text[1:]))
        if a != b and a.isascii() and b.isascii() and a.isalpha() and b.isalpha()
    ]
    if not choices:
        return text
    key = hashlib.sha256(text.encode()).digest()[:8]
    i = choices[int.from_bytes(key, "big") % len(choices)]
    return text[:i] + text[i + 1] + text[i] + text[i + 2 :]
