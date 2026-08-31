from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class MFState:
    user_factors: np.ndarray
    item_factors: np.ndarray
    user_bias: np.ndarray
    item_bias: np.ndarray
    global_mean: float


class SparseMatrixFactorization:
    def __init__(self, n_users: int, n_items: int, latent_dim: int = 50,
                 learning_rate: float = 0.01, regularization: float = 0.01,
                 epochs: int = 20, init_scale: float = 0.1, seed: int = 42):
        self.n_users = n_users
        self.n_items = n_items
        self.k = latent_dim
        self.lr = learning_rate
        self.reg = regularization
        self.epochs = epochs
        self.init_scale = init_scale
        self.seed = seed
        self.state: MFState | None = None

    def fit(self, users: np.ndarray, items: np.ndarray, ratings: np.ndarray,
            weights: np.ndarray | None = None):
        rng = np.random.default_rng(self.seed)
        if weights is None:
            weights = np.ones_like(ratings, dtype=float)
        U = rng.normal(0, self.init_scale, size=(self.n_users, self.k))
        V = rng.normal(0, self.init_scale, size=(self.n_items, self.k))
        bu = np.zeros(self.n_users, dtype=float)
        bi = np.zeros(self.n_items, dtype=float)
        mu = float(np.average(ratings, weights=weights))

        order = np.arange(len(ratings))
        for _ in range(self.epochs):
            rng.shuffle(order)
            for idx in order:
                u, i = int(users[idx]), int(items[idx])
                r = float(ratings[idx])
                w = float(weights[idx])
                pred = mu + bu[u] + bi[i] + np.dot(U[u], V[i])
                err = r - pred
                u_old = U[u].copy()
                U[u] += self.lr * w * (err * V[i] - self.reg * U[u])
                V[i] += self.lr * w * (err * u_old - self.reg * V[i])
                bu[u] += self.lr * w * (err - self.reg * bu[u])
                bi[i] += self.lr * w * (err - self.reg * bi[i])

        self.state = MFState(U, V, bu, bi, mu)
        return self

    def predict(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        if self.state is None:
            raise RuntimeError("Matrix factorization model is not fitted.")
        s = self.state
        pred = (
            s.global_mean
            + s.user_bias[users]
            + s.item_bias[items]
            + np.sum(s.user_factors[users] * s.item_factors[items], axis=1)
        )
        return pred

    def loss(self, users: np.ndarray, items: np.ndarray, ratings: np.ndarray,
             weights: np.ndarray | None = None) -> float:
        if weights is None:
            weights = np.ones_like(ratings, dtype=float)
        pred = self.predict(users, items)
        mse = np.average((ratings - pred) ** 2, weights=weights)
        s = self.state
        penalty = self.reg * (
            np.mean(s.user_factors ** 2) + np.mean(s.item_factors ** 2)
        )
        return float(mse + penalty)


@dataclass
class Harmony:
    learning_rate: float
    regularization: float
    init_scale: float
    objective: float = float("inf")


class HarmonySearchMF:
    """
    Computationally tractable Harmony Search for sparse matrix factorization.

    A harmony encodes MF control variables (learning rate, regularization,
    factor initialization scale). Each harmony is evaluated by fitting the same
    low-rank model on training interactions and measuring validation loss.

    This follows the manuscript's Harmony Memory / improvisation / selection
    principle without flattening millions of U,V entries into one giant vector.
    """
    def __init__(self, mf_cfg: dict, hs_cfg: dict, seed: int = 42):
        self.mf_cfg = mf_cfg
        self.hs_cfg = hs_cfg
        self.seed = seed
        self.best_harmony: Harmony | None = None
        self.best_model: SparseMatrixFactorization | None = None
        self.history: list[dict] = []

    def _bounds(self):
        return {
            "learning_rate": tuple(map(float, self.hs_cfg["search_learning_rate"])),
            "regularization": tuple(map(float, self.hs_cfg["search_regularization"])),
            "init_scale": tuple(map(float, self.hs_cfg["search_init_scale"])),
        }

    def _random_harmony(self, rng) -> Harmony:
        b = self._bounds()
        return Harmony(
            learning_rate=float(rng.uniform(*b["learning_rate"])),
            regularization=float(rng.uniform(*b["regularization"])),
            init_scale=float(rng.uniform(*b["init_scale"])),
        )

    def _clip(self, name: str, value: float) -> float:
        lo, hi = self._bounds()[name]
        return float(np.clip(value, lo, hi))

    def _evaluate(self, h: Harmony, n_users, n_items,
                  train_u, train_i, train_r, train_w,
                  val_u, val_i, val_r, val_w, eval_seed) -> tuple[float, SparseMatrixFactorization]:
        model = SparseMatrixFactorization(
            n_users=n_users,
            n_items=n_items,
            latent_dim=int(self.mf_cfg["latent_dim"]),
            learning_rate=h.learning_rate,
            regularization=h.regularization,
            epochs=int(self.mf_cfg["epochs"]),
            init_scale=h.init_scale,
            seed=eval_seed,
        )
        model.fit(train_u, train_i, train_r, train_w)
        objective = model.loss(val_u, val_i, val_r, val_w)
        return objective, model

    def fit(self, n_users, n_items,
            train_u, train_i, train_r, train_w,
            val_u, val_i, val_r, val_w,
            smoke: bool = False):
        rng = np.random.default_rng(self.seed)
        memory_size = int(self.hs_cfg["harmony_memory_size"])
        max_iter = int(self.hs_cfg["max_iterations"])
        patience = int(self.hs_cfg["patience"])
        if smoke:
            memory_size = min(memory_size, 6)
            max_iter = min(max_iter, 8)
            patience = min(patience, 4)

        memory = []
        for j in range(memory_size):
            h = self._random_harmony(rng)
            h.objective, _ = self._evaluate(
                h, n_users, n_items,
                train_u, train_i, train_r, train_w,
                val_u, val_i, val_r, val_w,
                self.seed + j
            )
            memory.append(h)
        memory.sort(key=lambda x: x.objective)

        best_prev = memory[0].objective
        stale = 0
        hmcr = float(self.hs_cfg["hmcr"])
        par = float(self.hs_cfg["pitch_adjustment_rate"])
        bw = float(self.hs_cfg["bandwidth"])
        tol = float(self.hs_cfg["convergence_tolerance"])

        for it in range(max_iter):
            values = {}
            for name in ("learning_rate", "regularization", "init_scale"):
                if rng.random() < hmcr:
                    source = memory[int(rng.integers(0, len(memory)))]
                    value = getattr(source, name)
                    if rng.random() < par:
                        lo, hi = self._bounds()[name]
                        value += rng.normal(0, bw * (hi - lo))
                else:
                    lo, hi = self._bounds()[name]
                    value = rng.uniform(lo, hi)
                values[name] = self._clip(name, value)

            new_h = Harmony(**values)
            new_h.objective, _ = self._evaluate(
                new_h, n_users, n_items,
                train_u, train_i, train_r, train_w,
                val_u, val_i, val_r, val_w,
                self.seed + 1000 + it
            )
            if new_h.objective < memory[-1].objective:
                memory[-1] = new_h
                memory.sort(key=lambda x: x.objective)

            current_best = memory[0].objective
            self.history.append({
                "iteration": it + 1,
                "best_objective": float(current_best),
                "learning_rate": memory[0].learning_rate,
                "regularization": memory[0].regularization,
                "init_scale": memory[0].init_scale,
            })

            if best_prev - current_best > tol:
                best_prev = current_best
                stale = 0
            else:
                stale += 1
                if stale >= patience:
                    break

        self.best_harmony = memory[0]
        best = self.best_harmony
        self.best_model = SparseMatrixFactorization(
            n_users=n_users,
            n_items=n_items,
            latent_dim=int(self.mf_cfg["latent_dim"]),
            learning_rate=best.learning_rate,
            regularization=best.regularization,
            epochs=int(self.mf_cfg["epochs"]),
            init_scale=best.init_scale,
            seed=self.seed,
        ).fit(train_u, train_i, train_r, train_w)
        return self

    def predict(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        if self.best_model is None:
            raise RuntimeError("HarmonySearchMF is not fitted.")
        return self.best_model.predict(users, items)
