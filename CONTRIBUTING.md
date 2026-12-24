# Development

Use a Python 3.11+ virtual environment. Install an editable checkout with the development extra.

```bash
python -m pip install -e ".[dev]"
python -m black --check byteintent tests
python -m pytest -q
```

The unit suite works offline. For a tokenizer change, include a case against the full-rescan reference. For a new classifier, include a gradient or behavioral test. Use synthetic text in tests.

For a new experimental result, document the data split, feature fit, random seeds and update budget. Keep the existing test set for evaluation only. Run `python -m byteintent all` followed by `python -m byteintent.audit`. Include the affected report files and explain any changes. Keep downloaded data, model binaries and local caches out of commits.

## Data and attribution

[BANKING77 by PolyAI](https://huggingface.co/datasets/PolyAI/banking77) is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [the paper](https://aclanthology.org/2020.nlp4convai-1.5/) and [preprocessing notes](EXPERIMENTS.md). Please do not submit raw customer records, course handouts or third-party assignment solutions.
