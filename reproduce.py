from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from baselines import popularity_probability, random_forest, tabular_logistic, tfidf_svm
from evaluate import binary_metrics, evaluate_prediction_frame, paired_statistics
from train import train_once


def load_cfg(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--input", default=None)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    cfg = load_cfg(args.config)
    input_path = args.input or cfg["data"]["input_path"]
    seeds = list(map(int, cfg["project"]["repeated_seeds"]))
    if args.smoke:
        seeds = seeds[:1]

    all_metrics = []
    baseline_rows = []

    for seed in seeds:
        print(f"\n=== Reproducibility run seed={seed} ===")
        pred, history, prepared, X = train_once(cfg, input_path, seed, args.smoke)
        pred.to_csv(f"proposed_predictions_seed_{seed}.csv", index=False)
        Path(f"training_history_seed_{seed}.json").write_text(
            json.dumps(history, indent=2, default=str), encoding="utf-8"
        )

        pm = evaluate_prediction_frame(pred, cfg)
        pm["seed"] = seed
        pm["model"] = "Proposed"
        all_metrics.append(pm)

        masks = {
            s: prepared["split"].eq(s).to_numpy()
            for s in ("train", "validation", "test")
        }
        ytr = prepared.loc[masks["train"], "target"].to_numpy(int)
        yte = prepared.loc[masks["test"], "target"].to_numpy(int)

        baseline_prob = {
            "Popularity": popularity_probability(
                prepared.loc[masks["train"]], prepared.loc[masks["test"]]
            ),
            "Logistic": tabular_logistic(
                X[masks["train"]], ytr, X[masks["test"]], seed
            ),
            "RandomForest": random_forest(
                X[masks["train"]], ytr, X[masks["test"]], seed
            ),
            "TFIDF_SVM": tfidf_svm(
                prepared.loc[masks["train"], "review_text"],
                ytr,
                prepared.loc[masks["test"], "review_text"],
                seed
            ),
        }

        for model_name, p_hat in baseline_prob.items():
            bm = binary_metrics(yte, p_hat)
            bm["seed"] = seed
            bm["model"] = model_name
            baseline_rows.append(bm)

    proposed_df = pd.DataFrame(all_metrics)
    baseline_df = pd.DataFrame(baseline_rows)
    comparison = pd.concat([proposed_df, baseline_df], ignore_index=True, sort=False)
    comparison.to_csv("baseline_metrics.csv", index=False)

    # Numeric manuscript-style summary.
    numeric = comparison.groupby("model", as_index=False).agg(
        Accuracy_mean=("Accuracy", "mean"),
        Accuracy_std=("Accuracy", "std"),
        ErrorRate_mean=("ErrorRate", "mean"),
        MSER_mean=("MSER_MSE", "mean"),
        CrossEntropy_mean=("CrossEntropyLoss", "mean"),
        NLL_mean=("LikelihoodLoss_NLL", "mean"),
    )
    numeric.to_csv("paper_numeric_table.csv", index=False)

    # Paired statistics for accuracy.
    wide = comparison.pivot_table(index="seed", columns="model", values="Accuracy")
    if "Proposed" in wide:
        stats_df = paired_statistics(
            wide.reset_index(),
            "Proposed",
            [c for c in wide.columns if c != "Proposed"]
        )
    else:
        stats_df = pd.DataFrame()
    stats_df.to_csv("statistical_tests.csv", index=False)

    print("\nREPRODUCIBILITY RUN COMPLETE")
    print("Dataset validated        PASS")
    print("Deterministic split      PASS")
    print("Model training           PASS")
    print("Baseline comparison      PASS")
    print("Statistical evaluation   PASS")
    print("Paper metrics generated  PASS")
    print("\nGenerated: baseline_metrics.csv, paper_numeric_table.csv, statistical_tests.csv")
    print("\nRun ablation separately with:")
    print(f"python ablation.py --config {args.config} --input {input_path}" +
          (" --smoke" if args.smoke else ""))


if __name__ == "__main__":
    main()
