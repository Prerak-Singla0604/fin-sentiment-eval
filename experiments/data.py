"""Loading and splitting the Financial PhraseBank sentiment data."""

import pandas as pd
from sklearn.model_selection import train_test_split

LABELS = ["negative", "neutral", "positive"]


def load_phrasebank(path):
    """Read a Financial PhraseBank file where each line is ``sentence@label``.

    Lines without a known label are skipped. The original files are latin-1 encoded.
    """
    rows = []
    with open(path, encoding="latin-1") as handle:
        for line in handle:
            line = line.strip()
            if "@" not in line:
                continue
            text, label = line.rsplit("@", 1)
            label = label.strip().lower()
            if text.strip() and label in LABELS:
                rows.append((text.strip(), label))
    frame = pd.DataFrame(rows, columns=["text", "label"])
    if frame.empty:
        raise ValueError(f"No labelled sentences found in {path}")
    return frame


def split_data(frame, test_size=0.2, seed=0):
    """Stratified train/test split so every class keeps its share."""
    missing = set(LABELS) - set(frame["label"])
    if missing:
        raise ValueError(f"Data has no examples for: {sorted(missing)}")
    train, test = train_test_split(
        frame, test_size=test_size, stratify=frame["label"], random_state=seed
    )
    return train.reset_index(drop=True), test.reset_index(drop=True)
