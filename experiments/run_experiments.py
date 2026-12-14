"""Run the baselines (and optionally FinBERT) on one split and save the results.

Example:
    python -m experiments.run_experiments --data Sentences_75Agree.txt --out results
    python -m experiments.run_experiments --data Sentences_75Agree.txt --out results --finbert
"""

import argparse
import json
import os

from experiments.baselines import build_baselines
from experiments.data import LABELS, load_phrasebank, split_data
from experiments.metrics import error_table, evaluate_predictions, plot_confusion_matrix


def run(data_path, out_dir, seed=0, test_size=0.2, include_finbert=False):
    os.makedirs(out_dir, exist_ok=True)
    train, test = split_data(load_phrasebank(data_path), test_size=test_size, seed=seed)

    predictions = {}
    for name, model in build_baselines(seed).items():
        model.fit(train["text"], train["label"])
        predictions[name] = list(model.predict(test["text"]))

    if include_finbert:
        from experiments.finbert_eval import predict_finbert

        predictions["finbert_pretrained"] = predict_finbert(test["text"])

    results = {"seed": seed, "train_size": len(train), "test_size": len(test), "models": {}}
    for name, predicted in predictions.items():
        scores = evaluate_predictions(test["label"], predicted)
        results["models"][name] = scores
        plot_confusion_matrix(
            scores["confusion_matrix"], LABELS, name, os.path.join(out_dir, f"confusion_{name}.png")
        )
        error_table(test["text"], test["label"], predicted).to_csv(
            os.path.join(out_dir, f"errors_{name}.csv"), index=False
        )

    with open(os.path.join(out_dir, "results.json"), "w") as handle:
        json.dump(results, handle, indent=2)
    with open(os.path.join(out_dir, "results.md"), "w") as handle:
        handle.write(results_table(results))
    return results


def results_table(results):
    lines = [
        f"Train: {results['train_size']} sentences, test: {results['test_size']} sentences, "
        f"seed {results['seed']}",
        "",
        "| Model | Accuracy | Macro F1 | Negative F1 | Neutral F1 | Positive F1 |",
        "|-------|----------|----------|-------------|------------|-------------|",
    ]
    for name, scores in results["models"].items():
        per_class = scores["per_class"]
        lines.append(
            f"| {name} | {scores['accuracy']:.3f} | {scores['macro_f1']:.3f} | "
            f"{per_class['negative']['f1']:.3f} | {per_class['neutral']['f1']:.3f} | "
            f"{per_class['positive']['f1']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--data", required=True, help="Financial PhraseBank file (sentence@label per line)")
    parser.add_argument("--out", default="results", help="Directory for results")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--finbert", action="store_true", help="Also evaluate ProsusAI/finbert (needs torch)")
    args = parser.parse_args()
    results = run(args.data, args.out, args.seed, args.test_size, args.finbert)
    print(results_table(results))


if __name__ == "__main__":
    main()
