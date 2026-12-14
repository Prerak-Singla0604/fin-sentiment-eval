import contextlib
import json
import os
import sys
import types

import numpy as np
import pytest

from experiments import finbert_eval
from experiments.run_experiments import run, run_seeds

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "sample_sentences.txt")


# ---- multi-seed runs -------------------------------------------------------------------

def test_run_seeds_summary_matches_per_seed_runs(tmp_path):
    summary = run_seeds(FIXTURE, str(tmp_path), seeds=[0, 1, 2])
    per_seed = [run(FIXTURE, str(tmp_path / f"again_{s}"), seed=s) for s in (0, 1, 2)]
    for name, entry in summary["models"].items():
        accuracies = np.array([r["models"][name]["accuracy"] for r in per_seed])
        assert entry["accuracy"]["mean"] == pytest.approx(accuracies.mean())
        assert entry["accuracy"]["std"] == pytest.approx(accuracies.std(ddof=1))
    for seed in (0, 1, 2):
        assert (tmp_path / f"seed_{seed}" / "results.json").exists()
    assert json.loads((tmp_path / "summary.json").read_text())["seeds"] == [0, 1, 2]
    assert "+/-" in (tmp_path / "summary.md").read_text()


def test_run_seeds_single_seed_has_zero_spread(tmp_path):
    summary = run_seeds(FIXTURE, str(tmp_path), seeds=[3])
    assert all(entry["macro_f1"]["std"] == 0.0 for entry in summary["models"].values())


def test_run_seeds_rejects_empty_seed_list(tmp_path):
    with pytest.raises(ValueError):
        run_seeds(FIXTURE, str(tmp_path), seeds=[])


# ---- FinBERT prediction logic, with stand-in torch and transformers ----------------------

class _Logits:
    def __init__(self, ids):
        self.ids = ids

    def argmax(self, dim=-1):
        return self

    def tolist(self):
        return list(self.ids)


class _Batch(dict):
    """Behaves like the tokenizer output: a dict whose values have .to(device)."""


class _Value:
    def __init__(self, items):
        self.items = items

    def to(self, device):
        return self


@pytest.fixture
def fake_hub(monkeypatch):
    """Install tiny fake torch/transformers modules. The 'model' predicts from the text itself."""
    calls = {"batches": [], "device": None}
    wanted = {"good": 0, "bad": 1, "flat": 2}  # label ids of the fake checkpoint

    torch = types.ModuleType("torch")
    torch.cuda = types.SimpleNamespace(is_available=lambda: False)
    torch.backends = types.SimpleNamespace()  # no mps attribute handling beyond getattr
    torch.no_grad = contextlib.nullcontext

    class Tokenizer:
        @classmethod
        def from_pretrained(cls, name):
            return cls()

        def __call__(self, batch, **kwargs):
            calls["batches"].append(list(batch))
            return _Batch(input_ids=_Value(list(batch)))

    class Model:
        config = types.SimpleNamespace(id2label={0: "Positive", 1: "NEGATIVE", 2: "neutral"})

        @classmethod
        def from_pretrained(cls, name):
            return cls()

        def to(self, device):
            calls["device"] = device
            return self

        def eval(self):
            return self

        def __call__(self, input_ids):
            return types.SimpleNamespace(logits=_Logits([wanted[t.split()[0]] for t in input_ids.items]))

    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = Tokenizer
    transformers.AutoModelForSequenceClassification = Model
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(finbert_eval, "_LOADED", {})
    return calls


def test_predict_finbert_uses_checkpoint_labels_and_keeps_order(fake_hub):
    texts = ["good news", "bad news", "flat day", "good again", "bad again"]
    predicted = finbert_eval.predict_finbert(texts, batch_size=2)
    assert predicted == ["positive", "negative", "neutral", "positive", "negative"]
    assert [len(b) for b in fake_hub["batches"]] == [2, 2, 1]
    assert fake_hub["device"] == "cpu"


def test_predict_finbert_loads_the_model_only_once(fake_hub):
    finbert_eval.predict_finbert(["good a"])
    first = finbert_eval._LOADED["ProsusAI/finbert"]
    finbert_eval.predict_finbert(["bad b"])
    assert finbert_eval._LOADED["ProsusAI/finbert"] is first


def test_predict_finbert_explains_missing_dependencies(monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # makes `import torch` raise ImportError
    monkeypatch.setattr(finbert_eval, "_LOADED", {})
    with pytest.raises(SystemExit) as error:
        finbert_eval.predict_finbert(["anything"])
    assert "pip install torch transformers" in str(error.value)
