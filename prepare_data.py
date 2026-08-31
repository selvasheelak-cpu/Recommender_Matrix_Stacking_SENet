from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from reliability_screening import ReliabilityConfig, score_reviews


ALIASES = {
    "user_id": ["user_id", "CustomerID", "customer_id", "reviewerID", "user", "userId"],
    "item_id": ["item_id", "ProductID", "product_id", "asin", "item", "itemId"],
    "rating": ["rating", "Rating", "overall", "stars", "score"],
    "review_text": ["review_text", "ReviewText", "reviewText", "text", "review"],
    "timestamp": ["timestamp", "Timestamp", "unixReviewTime", "reviewTime", "date"],
    "category": ["category", "Category", "main_cat", "product_category"],
    "price": ["price", "Price", "product_price"],
}


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def config_hash(cfg: dict) -> str:
    raw = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(raw).hexdigest()


def canonicalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename = {}
    for canonical, candidates in ALIASES.items():
        for c in candidates:
            if c in df.columns:
                rename[c] = canonical
                break
    return df.rename(columns=rename)


def parse_price(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str).str.replace(r"[^0-9.\-]", "", regex=True),
        errors="coerce",
    )


def parse_timestamp(series: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(series, errors="coerce")
    numeric_ratio = numeric.notna().mean()
    if numeric_ratio > 0.8:
        return pd.to_datetime(numeric, unit="s", errors="coerce", utc=True)
    return pd.to_datetime(series, errors="coerce", utc=True)


def chronological_split(df: pd.DataFrame, train_ratio: float, val_ratio: float,
                        min_user_interactions: int, seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    split = pd.Series(index=df.index, dtype="object")
    if "timestamp" not in df or df["timestamp"].isna().all():
        order = rng.permutation(df.index.to_numpy())
        n = len(order)
        n_train = int(n * train_ratio)
        n_val = int(n * val_ratio)
        split.loc[order[:n_train]] = "train"
        split.loc[order[n_train:n_train + n_val]] = "validation"
        split.loc[order[n_train + n_val:]] = "test"
        return split

    for _, idx in df.groupby("user_id").groups.items():
        idx = list(idx)
        if len(idx) < min_user_interactions:
            local = rng.permutation(idx)
        else:
            local = (
                df.loc[idx]
                .sort_values(["timestamp", "item_id"], na_position="last")
                .index.to_numpy()
            )
        n = len(local)
        if n == 1:
            split.loc[local] = "train"
            continue
        n_train = max(1, int(np.floor(n * train_ratio)))
        n_val = int(np.floor(n * val_ratio))
        if n >= 3:
            n_val = max(1, n_val)
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1 if n >= 3 else 0
        split.loc[local[:n_train]] = "train"
        split.loc[local[n_train:n_train + n_val]] = "validation"
        split.loc[local[n_train + n_val:]] = "test"

    unassigned = split.isna()
    if unassigned.any():
        split.loc[unassigned] = "train"
    return split


def prepare_dataframe(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    seed = int(cfg["project"]["seed"])
    dcfg = cfg["data"]
    df = canonicalize_columns(df.copy())

    required = ["user_id", "item_id", "rating", "review_text"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required canonical columns: {missing}")

    for optional in ["timestamp", "category", "price"]:
        if optional not in df.columns:
            df[optional] = np.nan

    df = df.dropna(subset=required).copy()
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df = df.dropna(subset=["rating"]).copy()
    df = df[(df["rating"] >= 1) & (df["rating"] <= 5)].copy()
    df["review_text"] = df["review_text"].astype(str)
    df["user_id"] = df["user_id"].astype(str)
    df["item_id"] = df["item_id"].astype(str)
    df["category"] = df["category"].fillna("unknown").astype(str)
    df["price"] = parse_price(df["price"])
    df["timestamp"] = parse_timestamp(df["timestamp"])

    if dcfg.get("max_rows"):
        df = df.sample(
            n=min(int(dcfg["max_rows"]), len(df)),
            random_state=seed
        ).sort_index()

    rcfg = ReliabilityConfig(
        base_score=cfg["reliability"]["base_score"],
        min_review_chars=dcfg["min_review_chars"],
        short_review_penalty=cfg["reliability"]["short_review_penalty"],
        exact_duplicate_penalty=cfg["reliability"]["exact_duplicate_penalty"],
        near_duplicate_penalty=cfg["reliability"]["near_duplicate_penalty"],
        rating_text_mismatch_penalty=cfg["reliability"]["rating_text_mismatch_penalty"],
        duplicate_user_item_penalty=cfg["reliability"]["duplicate_user_item_penalty"],
        burst_posting_penalty=cfg["reliability"]["burst_posting_penalty"],
        repetitive_user_template_penalty=cfg["reliability"]["repetitive_user_template_penalty"],
        minimum_score=cfg["reliability"]["minimum_score"],
        near_duplicate_similarity=dcfg["near_duplicate_similarity"],
        burst_window_hours=dcfg["burst_window_hours"],
        burst_count_threshold=dcfg["burst_count_threshold"],
    )
    df, reliability_summary = score_reviews(df, rcfg)

    df["target"] = (df["rating"] >= float(dcfg["positive_rating_threshold"])).astype(int)

    price_train_reference = df["price"].dropna()
    if len(price_train_reference):
        pmin, pmax = price_train_reference.min(), price_train_reference.max()
        denom = max(float(pmax - pmin), 1e-12)
        df["price_norm"] = ((df["price"] - pmin) / denom).clip(0, 1).fillna(0.0)
    else:
        pmin = pmax = None
        df["price_norm"] = 0.0

    df["review_length"] = df["review_text"].str.len().astype(float)
    df["review_word_count"] = df["review_text"].str.split().map(len).astype(float)
    df["rating_centered"] = (df["rating"] - 3.0) / 2.0
    df["timestamp_hour"] = df["timestamp"].dt.hour.fillna(0).astype(float) / 23.0
    df["timestamp_dow"] = df["timestamp"].dt.dayofweek.fillna(0).astype(float) / 6.0

    df["split"] = chronological_split(
        df,
        train_ratio=float(dcfg["train_ratio"]),
        val_ratio=float(dcfg["validation_ratio"]),
        min_user_interactions=int(dcfg["min_user_interactions_for_chronological_split"]),
        seed=seed,
    )

    metadata = {
        "config_hash": config_hash(cfg),
        "rows": int(len(df)),
        "users": int(df["user_id"].nunique()),
        "items": int(df["item_id"].nunique()),
        "split_counts": {k: int(v) for k, v in df["split"].value_counts().to_dict().items()},
        "timestamp_coverage": float(df["timestamp"].notna().mean()),
        "price_min": None if pmin is None else float(pmin),
        "price_max": None if pmax is None else float(pmax),
        "reliability": reliability_summary,
    }
    return df.reset_index(drop=True), metadata


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--input", default=None)
    args = p.parse_args()
    cfg = load_config(args.config)
    input_path = Path(args.input or cfg["data"]["input_path"])
    if not input_path.exists():
        raise FileNotFoundError(
            f"Input dataset not found: {input_path}. See DATASET.md."
        )

    df = pd.read_csv(input_path)
    prepared, metadata = prepare_dataframe(df, cfg)
    output_path = Path(cfg["data"]["prepared_path"])
    prepared.to_csv(output_path, index=False)
    Path("split_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str), encoding="utf-8"
    )
    Path("reliability_summary.json").write_text(
        json.dumps(metadata["reliability"], indent=2), encoding="utf-8"
    )
    print(f"Prepared {len(prepared):,} rows -> {output_path}")
    print(json.dumps(metadata["split_counts"], indent=2))


if __name__ == "__main__":
    main()
