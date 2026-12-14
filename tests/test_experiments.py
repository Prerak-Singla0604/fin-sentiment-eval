import json
import os

import pandas as pd
import pytest

from experiments.baselines import build_baselines
from experiments.data import LABELS, load_phrasebank, split_data
from experiments.metrics import error_table, evaluate_predictions
from experiments.run_experiments import run

FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "sample_sentences.txt")


def test_load_phrasebank_reads_text_and_labels():
    frame = load_phrasebank(FIXTURE)
    assert list(frame.columns) == ["text", "label"]
    assert len(frame) == 36
    assert set(frame["label"]) == set(LABELS)
    assert not frame["text"].str.contains("@").any()


def test_load_phrasebank_skips_unknown_labels_and_blank_lines(tmp_path):
    path = tmp_path / "data.txt"
    path.write_text("Good quarter.@positive\n\nno separator here\nOdd line@unknown\n", encoding="latin-1")
    frame = load_phrasebank(path)
    assert frame.to_dict("records") == [{"text": "Good quarter.", "label": "positive"}]


def test_load_phrasebank_rejects_empty_file(tmp_path):
    path = tmp_path / "empty.txt"
    path.write_text("", encoding="latin-1")
    with pytest.raises(ValueError):
        load_phrasebank(path)


def test_split_is_stratified_and_reproducible():
    frame = load_phrasebank(FIXTURE)
    train_a, test_a = split_data(frame, seed=1)
    train_b, test_b = split_data(frame, seed=1)
    assert test_a["text"].tolist() == test_b["text"].tolist()
    assert len(train_a) + len(test_a) == len(frame)
    assert set(test_a["label"]) == set(LABELS)
    assert not set(train_a["text"]) & set(test_a["text"])


def test_split_requires_every_class():
    frame = pd.DataFrame({"text": ["a", "b"], "label": ["positive", "negative"]})
    with pytest.raises(ValueError):
        split_data(frame)


def test_evaluate_predictions_perfect():
    scores = evaluate_predictions(["positive", "negative", "neutral"], ["positive", "negative", "neutral"])
    assert scores["accuracy"] == 1.0
    assert scores["macro_f1"] == 1.0
    assert scores["confusion_matrix"] == [[1, 0, 0], [0, 1, 0], [0, 0, 1]]


def test_evaluate_predictions_known_values():
    y_true = ["positive", "positive", "negative", "neutral"]
    y_pred = ["positive", "neutral", "negative", "neutral"]
    scores = evaluate_predictions(y_true, y_pred)
    assert scores["accuracy"] == 0.75
    positive = scores["per_class"]["positive"]
    assert positive["precision"] == 1.0
    assert positive["recall"] == 0.5
    assert positive["support"] == 2
    # rows are true labels, in the order negative, neutral, positive
    assert scores["confusion_matrix"] == [[1, 0, 0], [0, 1, 0], [0, 1, 1]]


def test_error_table_lists_only_mistakes():
    table = error_table(["a", "b", "c"], ["positive", "negative", "neutral"], ["positive", "neutral", "neutral"])
    assert table.to_dict("records") == [{"text": "b", "true": "negative", "predicted": "neutral"}]


def test_trained_baseline_beats_majority_class():
    frame = load_phrasebank(FIXTURE)
    models = build_baselines(seed=0)
    scores = {}
    for name, model in models.items():
        model.fit(frame["text"], frame["label"])
        scores[name] = evaluate_predictions(frame["label"], model.predict(frame["text"]))["accuracy"]
    assert scores["majority_class"] == pytest.approx(1 / 3)
    assert scores["tfidf_logreg"] > scores["majority_class"]
    assert scores["tfidf_linear_svm"] > scores["majority_class"]


def test_run_writes_all_outputs(tmp_path):
    results = run(FIXTURE, str(tmp_path), seed=0)
    assert set(results["models"]) == {"majority_class", "tfidf_logreg", "tfidf_linear_svm"}
    assert results["train_size"] + results["test_size"] == 36
    for name in results["models"]:
        assert (tmp_path / f"confusion_{name}.png").stat().st_size > 0
        assert (tmp_path / f"errors_{name}.csv").exists()
    saved = json.loads((tmp_path / "results.json").read_text())
    assert saved["models"]["tfidf_logreg"]["accuracy"] == results["models"]["tfidf_logreg"]["accuracy"]
    assert "| tfidf_logreg |" in (tmp_path / "results.md").read_text()
