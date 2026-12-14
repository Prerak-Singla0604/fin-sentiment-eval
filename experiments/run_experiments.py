"""Run the baselines (and optionally FinBERT) on one split and save the results.

Example:
    python -m experiments.run_experiments --data Sentences_75Agree.txt --out results
    python -m experiments.run_experiments --data Sentences_75Agree.txt --out results --finbert
    python -m experiments.run_experiments --data Sentences_75Agree.txt --out results --seeds 0 1 2 3 4
"""

import argparse
import json
import os

import numpy as np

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


def run_seeds(data_path, out_dir, seeds, test_size=0.2, include_finbert=False):
    """Repeat the experiment over several random splits and report mean and spread.

    A single split can flatter or punish a model by chance, so the summary gives the mean and
    sample standard deviation of accuracy and macro F1 across seeds. Per-seed outputs are saved
    under ``out_dir/seed_<n>``.
    """
    if not seeds:
        raise ValueError("Give at least one seed")
    os.makedirs(out_dir, exist_ok=True)
    runs = [
        run(data_path, os.path.join(out_dir, f"seed_{seed}"), seed, test_size, include_finbert)
        for seed in seeds
    ]
    summary = {"seeds": list(seeds), "models": {}}
    for name in runs[0]["models"]:
        entry = {}
        for metric in ("accuracy", "macro_f1"):
            values = np.array([result["models"][name][metric] for result in runs])
            entry[metric] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            }
        summary["models"][name] = entry
    with open(os.path.join(out_dir, "summary.json"), "w") as handle:
        json.dump(summary, handle, indent=2)
    with open(os.path.join(out_dir, "summary.md"), "w") as handle:
        handle.write(summary_table(summary))
    return summary


def summary_table(summary):
    lines = [
        f"Mean and standard deviation over {len(summary['seeds'])} splits (seeds {summary['seeds']})",
        "",
        "| Model | Accuracy | Macro F1 |",
        "|-------|----------|----------|",
    ]
    for name, entry in summary["models"].items():
        accuracy, macro_f1 = entry["accuracy"], entry["macro_f1"]
        lines.append(
            f"| {name} | {accuracy['mean']:.3f} +/- {accuracy['std']:.3f} | "
            f"{macro_f1['mean']:.3f} +/- {macro_f1['std']:.3f} |"
        )
    return "\n".join(lines) + "\n"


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
    parser.add_argument("--seeds", type=int, nargs="+", help="Repeat over several splits, e.g. --seeds 0 1 2 3 4")
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--finbert", action="store_true", help="Also evaluate ProsusAI/finbert (needs torch)")
    args = parser.parse_args()
    if args.seeds:
        print(summary_table(run_seeds(args.data, args.out, args.seeds, args.test_size, args.finbert)))
    else:
        print(results_table(run(args.data, args.out, args.seed, args.test_size, args.finbert)))


if __name__ == "__main__":
    main()
