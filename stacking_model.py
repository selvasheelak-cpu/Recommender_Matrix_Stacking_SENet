from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def make_base_models(seed: int) -> list[tuple[str, object]]:
    return [
        ("random_forest", RandomForestClassifier(
            n_estimators=300, max_depth=None, min_samples_leaf=2,
            class_weight="balanced_subsample", n_jobs=-1, random_state=seed
        )),
        ("extra_trees", ExtraTreesClassifier(
            n_estimators=300, min_samples_leaf=2,
            class_weight="balanced", n_jobs=-1, random_state=seed
        )),
        ("gradient_boosting", GradientBoostingClassifier(random_state=seed)),
        ("svm", make_pipeline(
            StandardScaler(),
            SVC(C=2.0, kernel="rbf", probability=True, class_weight="balanced",
                random_state=seed)
        )),
        ("logistic_regression", make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, class_weight="balanced", random_state=seed)
        )),
    ]


def _fit_with_optional_weight(model, X, y, weight):
    try:
        model.fit(X, y, sample_weight=weight)
    except (TypeError, ValueError):
        # Pipelines require step-specific sample-weight names. Fit without the
        # weight when the estimator does not expose a common interface.
        model.fit(X, y)
    return model


@dataclass
class LeakageResistantStacker:
    seed: int = 42
    folds: int = 5

    def __post_init__(self):
        self.base_models = make_base_models(self.seed)
        self.fitted_models: list[tuple[str, object]] = []
        self.meta_model = LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=self.seed
        )

    def fit(self, X: np.ndarray, y: np.ndarray,
            sample_weight: np.ndarray | None = None):
        if sample_weight is None:
            sample_weight = np.ones(len(y), dtype=float)
        class_counts = np.bincount(y.astype(int), minlength=2)
        max_splits = int(class_counts.min()) if class_counts.min() > 0 else 2
        n_splits = max(2, min(self.folds, max_splits))
        cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=self.seed)

        oof = np.zeros((len(y), len(self.base_models)), dtype=float)
        for model_idx, (_, model) in enumerate(self.base_models):
            for train_idx, hold_idx in cv.split(X, y):
                m = clone(model)
                _fit_with_optional_weight(
                    m, X[train_idx], y[train_idx], sample_weight[train_idx]
                )
                oof[hold_idx, model_idx] = m.predict_proba(X[hold_idx])[:, 1]

        self.meta_model.fit(oof, y, sample_weight=sample_weight)

        self.fitted_models = []
        for name, model in self.base_models:
            m = clone(model)
            _fit_with_optional_weight(m, X, y, sample_weight)
            self.fitted_models.append((name, m))
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        if not self.fitted_models:
            raise RuntimeError("Stacker has not been fitted.")
        return np.column_stack([
            model.predict_proba(X)[:, 1]
            for _, model in self.fitted_models
        ])

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        meta_X = self.transform(X)
        return self.meta_model.predict_proba(meta_X)

    def base_probabilities(self, X: np.ndarray) -> dict[str, np.ndarray]:
        return {
            name: model.predict_proba(X)[:, 1]
            for name, model in self.fitted_models
        }
