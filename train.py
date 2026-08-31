from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from capsule_senet import extract_embeddings, train_capsule_senet
from harmony_mf import HarmonySearchMF
from prepare_data import prepare_dataframe
from stacking_model import LeakageResistantStacker


NUMERIC_COLS = [
    "rating_centered", "price_norm", "review_length", "review_word_count",
    "text_polarity", "timestamp_hour", "timestamp_dow", "reliability_score",
]


def set_seeds(seed: int, deterministic: bool = True):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.use_deterministic_algorithms(False)


def load_cfg(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_features(df: pd.DataFrame, cfg: dict):
    train_mask = df["split"].eq("train")
    text_cfg = cfg["data"]

    vectorizer = TfidfVectorizer(
        max_features=int(text_cfg["text_max_features"]),
        min_df=int(text_cfg["text_min_df"]),
        ngram_range=(1, int(text_cfg["text_ngram_max"])),
        strip_accents="unicode",
        sublinear_tf=True,
    )
    X_text_train = vectorizer.fit_transform(df.loc[train_mask, "review_text"])
    X_text_all = vectorizer.transform(df["review_text"])

    # Dense SVD-like compression is intentionally avoided to keep dependencies
    # minimal. Select the most globally weighted TF-IDF columns.
    importance = np.asarray(X_text_train.mean(axis=0)).ravel()
    keep_n = min(256, len(importance))
    if keep_n:
        keep = np.argpartition(importance, -keep_n)[-keep_n:]
        text_dense = X_text_all[:, keep].toarray().astype(np.float32)
    else:
        text_dense = np.zeros((len(df), 1), dtype=np.float32)

    scaler = StandardScaler()
    numeric_train = df.loc[train_mask, NUMERIC_COLS].fillna(0.0)
    scaler.fit(numeric_train)
    numeric_all = scaler.transform(df[NUMERIC_COLS].fillna(0.0)).astype(np.float32)

    enc = OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=100)
    enc.fit(df.loc[train_mask, ["category"]])
    cat_all = enc.transform(df[["category"]]).astype(np.float32)

    X = np.hstack([numeric_all, cat_all, text_dense]).astype(np.float32)
    return X


def encode_entities(df: pd.DataFrame):
    users = {u: i for i, u in enumerate(df["user_id"].astype(str).unique())}
    items = {v: i for i, v in enumerate(df["item_id"].astype(str).unique())}
    return (
        df["user_id"].map(users).to_numpy(np.int64),
        df["item_id"].map(items).to_numpy(np.int64),
        users,
        items,
    )


def normalize_rating_to_probability(rating_pred, min_rating=1.0, max_rating=5.0):
    p = (np.asarray(rating_pred) - min_rating) / max(max_rating - min_rating, 1e-12)
    return np.clip(p, 0.0, 1.0)


def train_once(cfg: dict, input_path: str, seed: int, smoke: bool = False):
    set_seeds(seed, cfg["project"].get("deterministic_torch", True))
    raw = pd.read_csv(input_path)
    if smoke and len(raw) > 12000:
        raw = raw.sample(12000, random_state=seed)

    df, metadata = prepare_dataframe(raw, cfg)
    X = build_features(df, cfg)

    masks = {
        name: df["split"].eq(name).to_numpy()
        for name in ("train", "validation", "test")
    }
    if masks["validation"].sum() == 0 or masks["test"].sum() == 0:
        raise ValueError("Validation/test split is empty. Dataset is too small.")

    cap_cfg = dict(cfg["capsule_senet"])
    mf_cfg = dict(cfg["matrix_factorization"])
    hs_cfg = dict(cfg["harmony_search"])
    if smoke:
        cap_cfg["epochs"] = min(2, int(cap_cfg["epochs"]))
        cap_cfg["batch_size"] = min(128, int(cap_cfg["batch_size"]))
        mf_cfg["epochs"] = min(3, int(mf_cfg["epochs"]))

    y = df["target"].to_numpy(int)
    weights = df["reliability_score"].to_numpy(float)

    capsule = train_capsule_senet(
        X[masks["train"]], y[masks["train"]], weights[masks["train"]],
        X[masks["validation"]], y[masks["validation"]],
        cap_cfg, seed
    )
    capsule_prob, embeddings, attention = extract_embeddings(
        capsule.model, X, batch_size=2048
    )

    stacker = LeakageResistantStacker(seed=seed, folds=int(cfg["stacking"]["folds"]))
    stacker.fit(
        embeddings[masks["train"]],
        y[masks["train"]],
        weights[masks["train"]],
    )
    stacking_prob = stacker.predict_proba(embeddings)[:, 1]

    user_idx, item_idx, user_map, item_map = encode_entities(df)
    hs = HarmonySearchMF(mf_cfg, hs_cfg, seed=seed)
    hs.fit(
        n_users=len(user_map),
        n_items=len(item_map),
        train_u=user_idx[masks["train"]],
        train_i=item_idx[masks["train"]],
        train_r=df.loc[masks["train"], "rating"].to_numpy(float),
        train_w=weights[masks["train"]],
        val_u=user_idx[masks["validation"]],
        val_i=item_idx[masks["validation"]],
        val_r=df.loc[masks["validation"], "rating"].to_numpy(float),
        val_w=weights[masks["validation"]],
        smoke=smoke,
    )
    mf_rating = hs.predict(user_idx, item_idx)
    mf_prob = normalize_rating_to_probability(
        mf_rating,
        min_rating=float(mf_cfg["min_rating"]),
        max_rating=float(mf_cfg["max_rating"]),
    )

    sw = float(cfg["fusion"]["stacking_weight"])
    mw = float(cfg["fusion"]["matrix_factorization_weight"])
    denom = max(sw + mw, 1e-12)
    final_prob = np.clip((sw * stacking_prob + mw * mf_prob) / denom, 0, 1)

    pred = df[[
        "user_id", "item_id", "rating", "target", "split", "reliability_score"
    ]].copy()
    pred["capsule_probability"] = capsule_prob
    pred["stacking_probability"] = stacking_prob
    pred["mf_rating_prediction"] = mf_rating
    pred["mf_probability"] = mf_prob
    pred["final_probability"] = final_prob

    result = {
        "seed": seed,
        "metadata": metadata,
        "capsule_history": capsule.history,
        "best_validation_loss": capsule.best_validation_loss,
        "harmony_best": None if hs.best_harmony is None else hs.best_harmony.__dict__,
        "harmony_history": hs.history,
        "mean_capsule_attention": attention.mean(axis=0).tolist(),
    }
    return pred, result, df, X


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--input", default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    cfg = load_cfg(args.config)
    input_path = args.input or cfg["data"]["input_path"]
    seed = args.seed if args.seed is not None else int(cfg["project"]["seed"])
    pred, result, _, _ = train_once(cfg, input_path, seed, args.smoke)

    pred.to_csv("proposed_predictions.csv", index=False)
    Path("training_history.json").write_text(
        json.dumps(result, indent=2, default=str), encoding="utf-8"
    )
    print("Saved proposed_predictions.csv and training_history.json")


if __name__ == "__main__":
    main()
