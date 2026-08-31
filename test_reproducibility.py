from __future__ import annotations

import argparse
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from harmony_mf import SparseMatrixFactorization
from prepare_data import prepare_dataframe
from reliability_screening import ReliabilityConfig, score_reviews


def load_cfg(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def synthetic_frame(n=240, seed=42):
    rng = np.random.default_rng(seed)
    users = [f"U{j:03d}" for j in range(24)]
    items = [f"P{j:03d}" for j in range(40)]
    rows = []
    base = pd.Timestamp("2025-01-01", tz="UTC")
    for j in range(n):
        rating = int(rng.integers(1, 6))
        text = "excellent useful product" if rating >= 4 else "poor product disappointed"
        rows.append({
            "CustomerID": rng.choice(users),
            "ProductID": rng.choice(items),
            "Rating": rating,
            "ReviewText": text + f" sample {j}",
            "Timestamp": base + pd.Timedelta(hours=j),
            "Category": rng.choice(["electronics", "home", "books"]),
            "Price": float(rng.uniform(5, 500)),
        })
    return pd.DataFrame(rows)


def assert_no_row_overlap(prepared):
    train = set(prepared.index[prepared["split"].eq("train")])
    val = set(prepared.index[prepared["split"].eq("validation")])
    test = set(prepared.index[prepared["split"].eq("test")])
    assert not train & val
    assert not train & test
    assert not val & test


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    args = p.parse_args()
    cfg = load_cfg(args.config)

    raw = synthetic_frame()
    a, meta_a = prepare_dataframe(raw, cfg)
    b, meta_b = prepare_dataframe(raw, cfg)

    assert a["split"].tolist() == b["split"].tolist(), "Split is not deterministic."
    assert np.allclose(a["reliability_score"], b["reliability_score"])
    assert a["reliability_score"].between(0, 1).all()
    assert set(a["split"]).issubset({"train", "validation", "test"})
    assert_no_row_overlap(a)

    # Reliability-score range sanity.
    rcfg = ReliabilityConfig()
    scored, _ = score_reviews(a[["user_id", "item_id", "rating", "review_text", "timestamp"]], rcfg)
    assert scored["reliability_score"].between(rcfg.minimum_score, 1).all()

    # Sparse MF should learn a finite objective.
    users = pd.Categorical(a["user_id"]).codes.astype(np.int64)
    items = pd.Categorical(a["item_id"]).codes.astype(np.int64)
    ratings = a["rating"].to_numpy(float)
    weights = a["reliability_score"].to_numpy(float)
    mf = SparseMatrixFactorization(
        n_users=int(users.max()) + 1,
        n_items=int(items.max()) + 1,
        latent_dim=8,
        epochs=2,
        seed=42,
    ).fit(users, items, ratings, weights)
    pred = mf.predict(users[:20], items[:20])
    assert np.isfinite(pred).all()

    print("All reproducibility sanity checks passed.")
    print(json.dumps({
        "deterministic_split": True,
        "reliability_range": True,
        "split_disjointness": True,
        "matrix_factorization_finite": True,
        "rows": len(a),
        "split_counts": meta_a["split_counts"],
    }, indent=2))


if __name__ == "__main__":
    main()
