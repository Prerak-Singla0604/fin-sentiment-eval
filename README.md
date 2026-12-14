# fin-sentiment-eval

Experiments for comparing financial sentiment classifiers on the Financial PhraseBank:
classical baselines (majority class, TF-IDF with logistic regression, TF-IDF with a linear SVM)
and the pretrained FinBERT model, with per-class metrics, confusion matrices and error analysis.

## What this repository adds

- `experiments/data.py`: loads Financial PhraseBank files and makes a stratified, seeded split.
- `experiments/baselines.py`: scikit-learn baselines.
- `experiments/finbert_eval.py`: predictions from a pretrained FinBERT checkpoint.
- `experiments/metrics.py`: accuracy, macro and per-class precision, recall and F1, confusion matrices, misclassified-sentence tables.
- `experiments/run_experiments.py`: runs everything on one split (or several, with `--seeds`) and writes `results.json`, `results.md`, confusion matrix images and one error CSV per model. With several seeds it also writes the mean and standard deviation of accuracy and macro F1.
- `tests/`: unit tests and an end-to-end run on a small hand-written sample.

The `finbert/`, `scripts/`, `notebooks/`, `main.py` and Docker files are unchanged from the project this work builds on (see Attribution).

## Run it

```bash
pip install scikit-learn pandas numpy matplotlib pytest
python -m pytest tests

# Download Financial PhraseBank yourself (it is not included; it has its own license), then:
python -m experiments.run_experiments --data Sentences_75Agree.txt --out results

# Repeat over five random splits and report mean and spread:
python -m experiments.run_experiments --data Sentences_75Agree.txt --out results --seeds 0 1 2 3 4

# Also evaluate pretrained FinBERT (needs torch, transformers and access to huggingface.co):
pip install torch transformers
python -m experiments.run_experiments --data Sentences_75Agree.txt --out results --finbert
```

## Status and limitations

- The 16 tests pass on a tiny synthetic sample. The FinBERT code is tested with stand-in torch and transformers modules (label mapping, batching, order, one-time loading), but it has not been run against the real model. No results on the real Financial PhraseBank are included yet.
- `ProsusAI/finbert` was trained on the Financial PhraseBank, so scoring it on a PhraseBank test split is optimistic. Treat that number as an upper reference, and compare models on a different financial dataset before drawing conclusions.
- The sample in `tests/fixtures` exists only to test the code. Do not read model scores from it.

## Attribution

This project builds on [ProsusAI/finBERT](https://github.com/ProsusAI/finBERT), licensed under
Apache-2.0 (see `LICENSE`, `NOTICE` and `README.upstream.md`). The license covers the code only;
the model weights and the Financial PhraseBank dataset have their own terms.
