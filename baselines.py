from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV

from harmony_mf import SparseMatrixFactorization


def popularity_probability(train_df, test_df):
    item_rate = train_df.groupby("item_id")["target"].mean()
    global_rate = float(train_df["target"].mean())
    return test_df["item_id"].map(item_rate).fillna(global_rate).to_numpy(float)


def tabular_logistic(X_train, y_train, X_test, seed=42):
    m = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
    )
    m.fit(X_train, y_train)
    return m.predict_proba(X_test)[:, 1]


def random_forest(X_train, y_train, X_test, seed=42):
    m = RandomForestClassifier(
        n_estimators=300, class_weight="balanced_subsample",
        random_state=seed, n_jobs=-1
    )
    m.fit(X_train, y_train)
    return m.predict_proba(X_test)[:, 1]


def tfidf_svm(train_text, y_train, test_text, seed=42):
    vec = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), min_df=2)
    Xtr = vec.fit_transform(train_text)
    Xte = vec.transform(test_text)
    base = LinearSVC(class_weight="balanced", random_state=seed)
    model = CalibratedClassifierCV(base, cv=3)
    model.fit(Xtr, y_train)
    return model.predict_proba(Xte)[:, 1]


def local_matrix_factorization(
    train_u, train_i, train_r, train_w, test_u, test_i,
    n_users, n_items, cfg, seed=42
):
    model = SparseMatrixFactorization(
        n_users=n_users,
        n_items=n_items,
        latent_dim=int(cfg["latent_dim"]),
        learning_rate=float(cfg["learning_rate"]),
        regularization=float(cfg["regularization"]),
        epochs=int(cfg["epochs"]),
        seed=seed,
    ).fit(train_u, train_i, train_r, train_w)
    return model.predict(test_u, test_i)
