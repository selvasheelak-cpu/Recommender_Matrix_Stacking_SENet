from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from baselines import local_matrix_factorization
from evaluate import binary_metrics
from train import build_features, encode_entities
from prepare_data import prepare_dataframe
from stacking_model import LeakageResistantStacker
from capsule_senet import train_capsule_senet, extract_embeddings
from harmony_mf import HarmonySearchMF


def load_cfg(path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _prob_from_rating(x):
    return np.clip((np.asarray(x) - 1.0) / 4.0, 0, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--input", default=None)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    cfg = load_cfg(args.config)
    seed = int(cfg["project"]["seed"])
    raw = pd.read_csv(args.input or cfg["data"]["input_path"])
    if args.smoke and len(raw) > 10000:
        raw = raw.sample(10000, random_state=seed)
    df, _ = prepare_dataframe(raw, cfg)
    X = build_features(df, cfg)
    y = df["target"].to_numpy(int)
    w = df["reliability_score"].to_numpy(float)
    masks = {s: df["split"].eq(s).to_numpy() for s in ["train", "validation", "test"]}
    u, i, umap, imap = encode_entities(df)

    rows = []

    # A0: standard MF
    mf_pred = local_matrix_factorization(
        u[masks["train"]], i[masks["train"]],
        df.loc[masks["train"], "rating"].to_numpy(float),
        np.ones(masks["train"].sum()),
        u[masks["test"]], i[masks["test"]],
        len(umap), len(imap), cfg["matrix_factorization"], seed
    )
    rows.append({"variant": "A0_MF_only", **binary_metrics(
        y[masks["test"]], _prob_from_rating(mf_pred)
    )})

    # A1: HS-MF with reliability
    hs = HarmonySearchMF(cfg["matrix_factorization"], cfg["harmony_search"], seed)
    hs.fit(
        len(umap), len(imap),
        u[masks["train"]], i[masks["train"]],
        df.loc[masks["train"], "rating"].to_numpy(float), w[masks["train"]],
        u[masks["validation"]], i[masks["validation"]],
        df.loc[masks["validation"], "rating"].to_numpy(float), w[masks["validation"]],
        smoke=args.smoke
    )
    hsp = _prob_from_rating(hs.predict(u[masks["test"]], i[masks["test"]]))
    rows.append({"variant": "A1_Harmony_MF", **binary_metrics(y[masks["test"]], hsp)})

    # A2: linear classifier on raw features
    lin = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, random_state=seed))
    lin.fit(X[masks["train"]], y[masks["train"]])
    lp = lin.predict_proba(X[masks["test"]])[:, 1]
    rows.append({"variant": "A2_Raw_feature_classifier", **binary_metrics(
        y[masks["test"]], lp
    )})

    # Capsule representation
    cap_cfg = dict(cfg["capsule_senet"])
    if args.smoke:
        cap_cfg["epochs"] = min(2, int(cap_cfg["epochs"]))
    capsule = train_capsule_senet(
        X[masks["train"]], y[masks["train"]], w[masks["train"]],
        X[masks["validation"]], y[masks["validation"]], cap_cfg, seed
    )
    cap_prob, emb, _ = extract_embeddings(capsule.model, X)
    rows.append({"variant": "A3_Capsule_SE_only", **binary_metrics(
        y[masks["test"]], cap_prob[masks["test"]]
    )})

    stack = LeakageResistantStacker(seed=seed, folds=int(cfg["stacking"]["folds"]))
    stack.fit(emb[masks["train"]], y[masks["train"]], w[masks["train"]])
    sp = stack.predict_proba(emb[masks["test"]])[:, 1]
    rows.append({"variant": "A4_Capsule_SE_Stacking", **binary_metrics(
        y[masks["test"]], sp
    )})

    sw, mw = float(cfg["fusion"]["stacking_weight"]), float(cfg["fusion"]["matrix_factorization_weight"])
    fused = np.clip((sw * sp + mw * hsp) / max(sw + mw, 1e-12), 0, 1)
    rows.append({"variant": "A5_Complete_framework", **binary_metrics(
        y[masks["test"]], fused
    )})

    result = pd.DataFrame(rows)
    result.to_csv("ablation_metrics.csv", index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
