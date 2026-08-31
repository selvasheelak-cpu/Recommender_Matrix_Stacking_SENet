from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.metrics import (
    accuracy_score, adjusted_rand_score, log_loss, mean_absolute_error,
    mean_squared_error, rand_score
)
from sklearn.metrics.pairwise import pairwise_distances


EPS = 1e-12


def load_cfg(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def dunn_index(X: np.ndarray, labels: np.ndarray) -> float:
    unique = np.unique(labels)
    if len(unique) < 2:
        return float("nan")
    max_intra = 0.0
    min_inter = float("inf")
    centroids = {}
    for c in unique:
        points = X[labels == c]
        centroids[c] = points.mean(axis=0)
        if len(points) > 1:
            # Scalable approximation for large clusters: diameter from centroid.
            radius = np.linalg.norm(points - centroids[c], axis=1).max()
            max_intra = max(max_intra, 2.0 * radius)
    for i, a in enumerate(unique):
        for b in unique[i + 1:]:
            dist = np.linalg.norm(centroids[a] - centroids[b])
            min_inter = min(min_inter, dist)
    return float(min_inter / max(max_intra, EPS))


def binary_metrics(y, p):
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1 - 1e-7)
    y = np.asarray(y, dtype=int)
    pred = (p >= 0.5).astype(int)
    acc = accuracy_score(y, pred)
    ce = log_loss(y, np.c_[1 - p, p], labels=[0, 1])
    nll = -float(np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    mse = mean_squared_error(y, p)
    return {
        "Accuracy": float(acc),
        "ErrorRate": float(1 - acc),
        "MSER_MSE": float(mse),
        "CrossEntropyLoss": float(ce),
        "LikelihoodLoss_NLL": float(nll),
    }


def rating_metrics(rating, rating_pred):
    rating = np.asarray(rating, dtype=float)
    pred = np.asarray(rating_pred, dtype=float)
    return {
        "MAE": float(mean_absolute_error(rating, pred)),
        "RMSE": float(np.sqrt(mean_squared_error(rating, pred))),
    }


def ranking_metrics(df: pd.DataFrame, prob_col: str, k: int = 10):
    precisions, recalls, f1s, hits, ndcgs, aps = [], [], [], [], [], []
    for _, g in df.groupby("user_id"):
        if len(g) < 2:
            continue
        g = g.sort_values(prob_col, ascending=False).head(k)
        rel = g["target"].to_numpy(int)
        n_rel_total = int(df.loc[df["user_id"].eq(g["user_id"].iloc[0]), "target"].sum())
        tp = int(rel.sum())
        precision = tp / max(1, len(g))
        recall = tp / max(1, n_rel_total)
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(2 * precision * recall / max(EPS, precision + recall))
        hits.append(float(tp > 0))
        discount = 1 / np.log2(np.arange(2, len(rel) + 2))
        dcg = float(np.sum(rel * discount))
        ideal = np.sort(rel)[::-1]
        idcg = float(np.sum(ideal * discount))
        ndcgs.append(dcg / max(EPS, idcg))
        cumsum = np.cumsum(rel)
        precision_at = cumsum / np.arange(1, len(rel) + 1)
        aps.append(float(np.sum(precision_at * rel) / max(1, rel.sum())))
    return {
        "Precision@K": float(np.mean(precisions)) if precisions else float("nan"),
        "Recall@K": float(np.mean(recalls)) if recalls else float("nan"),
        "F1@K": float(np.mean(f1s)) if f1s else float("nan"),
        "HitRate@K": float(np.mean(hits)) if hits else float("nan"),
        "NDCG@K": float(np.mean(ndcgs)) if ndcgs else float("nan"),
        "MAP@K": float(np.mean(aps)) if aps else float("nan"),
    }


def clustering_metrics(df: pd.DataFrame, feature_cols: list[str], k: int, seed: int):
    X = df[feature_cols].to_numpy(float)
    if len(X) < max(3, k):
        return {"RandIndex": float("nan"), "AdjustedRandIndex": float("nan"),
                "DunnIndex": float("nan")}
    clusters = KMeans(n_clusters=min(k, len(X)), random_state=seed, n_init=10).fit_predict(X)
    # Binary target is not intrinsically a cluster label; this is provided to
    # reproduce the manuscript-style metric while making the assumption explicit.
    y = df["target"].to_numpy(int)
    return {
        "RandIndex": float(rand_score(y, clusters)),
        "AdjustedRandIndex": float(adjusted_rand_score(y, clusters)),
        "DunnIndex": dunn_index(X, clusters),
    }


def evaluate_prediction_frame(df: pd.DataFrame, cfg: dict, prob_col="final_probability"):
    test = df[df["split"].eq("test")].copy()
    out = {}
    out.update(binary_metrics(test["target"], test[prob_col]))
    if "mf_rating_prediction" in test:
        out.update(rating_metrics(test["rating"], test["mf_rating_prediction"]))
    out.update(ranking_metrics(test, prob_col, int(cfg["evaluation"]["top_k"])))
    feature_cols = [c for c in [
        "final_probability", "stacking_probability", "mf_probability",
        "reliability_score"
    ] if c in test.columns]
    if feature_cols:
        out.update(clustering_metrics(
            test, feature_cols, int(cfg["evaluation"]["clustering_k"]),
            int(cfg["project"]["seed"])
        ))
    return out


def paired_statistics(run_table: pd.DataFrame, proposed_col: str, baseline_cols: list[str]):
    rows = []
    pvals = []
    for col in baseline_cols:
        a = run_table[proposed_col].to_numpy(float)
        b = run_table[col].to_numpy(float)
        mask = np.isfinite(a) & np.isfinite(b)
        a, b = a[mask], b[mask]
        if len(a) < 2:
            continue
        diff = a - b
        t_p = float(stats.ttest_rel(a, b).pvalue)
        try:
            w_p = float(stats.wilcoxon(a, b, zero_method="wilcox").pvalue)
        except ValueError:
            w_p = 1.0
        d = float(diff.mean() / max(diff.std(ddof=1), EPS))
        row = {
            "comparison": f"{proposed_col} vs {col}",
            "n": len(a),
            "mean_difference": float(diff.mean()),
            "paired_t_p": t_p,
            "wilcoxon_p": w_p,
            "cohens_d": d,
        }
        rows.append(row)
        pvals.append(t_p)

    # Holm correction
    if rows:
        order = np.argsort(pvals)
        m = len(pvals)
        adjusted = np.empty(m)
        running = 0.0
        for rank, idx in enumerate(order):
            val = min(1.0, (m - rank) * pvals[idx])
            running = max(running, val)
            adjusted[idx] = running
        for row, adj in zip(rows, adjusted):
            row["holm_adjusted_p"] = float(adj)
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--predictions", default="proposed_predictions.csv")
    args = p.parse_args()

    cfg = load_cfg(args.config)
    df = pd.read_csv(args.predictions)
    metrics = evaluate_prediction_frame(df, cfg)
    Path("proposed_metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    pd.DataFrame([metrics]).to_csv("paper_numeric_table.csv", index=False)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
