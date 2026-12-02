"""Prefix risk models (paper, Sect. 4.3).

Three implementations are provided:

* ``GBDTRiskModel`` - dependency-free, pure-Python histogram gradient boosted
  decision trees (log-loss, L2-regularised leaves, depth-3 trees).  Matches the
  paper's LightGBM gradient-boosted tree paradigm without external packages and
  learns nonlinear feature interactions directly from the general five feature
  groups without hand-crafted fault interaction rules.
* ``LogisticRiskModel`` - dependency-free, standardised L2 logistic regression
  trained with full-batch gradient descent (linear baseline).
* ``LightGBMRiskModel`` - thin adapter for ``lightgbm`` when installed.

All models expose ``predict_one`` / ``predict_many`` returning probabilities
``p_hat_h(sigma_<=t) in (0, 1)``.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence


def _sigmoid(z: float) -> float:
    if z >= 0:
        if z > 35.0:
            return 1.0 - 1e-15
        return 1.0 / (1.0 + math.exp(-z))
    if z < -35.0:
        return 1e-15
    ez = math.exp(z)
    return ez / (1.0 + ez)


# --------------------------------------------------------------- pure-Python GBDT
class GBDTRiskModel:
    """Histogram-binned gradient boosted decision trees for binary risk estimation.

    Uses second-order Newton leaf updates (XGBoost / LightGBM style):
        leaf_value = -sum(g_i) / (sum(h_i) + reg_lambda)
        split_gain = 0.5 * (G_L^2 / (H_L + lam) + G_R^2 / (H_R + lam)
                            - (G_L + G_R)^2 / (H_L + H_R + lam)) - min_gain
    """

    def __init__(
        self,
        n_estimators: int = 45,
        learning_rate: float = 0.14,
        max_depth: int = 4,
        max_bins: int = 16,
        min_child_weight: float = 6.0,
        reg_lambda: float = 3.0,
        min_gain: float = 0.08,
        subsample: float = 0.75,
        colsample: float = 0.85,
        seed: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.max_bins = max_bins
        self.min_child_weight = min_child_weight
        self.reg_lambda = reg_lambda
        self.min_gain = min_gain
        self.subsample = subsample
        self.colsample = colsample
        self.seed = seed
        self.base_score: float = 0.0
        self.trees: list[dict[str, Any]] = []
        self.feature_gains: list[float] = []

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> "GBDTRiskModel":
        if not X:
            raise ValueError("empty training set")
        n = len(X)
        d = len(X[0])
        positives = sum(int(v) for v in y)
        p0 = min(max(positives / n, 1e-5), 1.0 - 1e-5)
        self.base_score = math.log(p0 / (1.0 - p0))
        self.trees = []
        self.feature_gains = [0.0] * d

        thresholds: list[list[float]] = []
        col_bins: list[list[int]] = []
        active_features: list[int] = []

        for j in range(d):
            col = [float(row[j]) for row in X]
            uniq = sorted(set(col))
            if len(uniq) <= 1:
                thresholds.append([])
                col_bins.append([0] * n)
                continue
            active_features.append(j)
            if len(uniq) <= self.max_bins:
                cuts = [(uniq[i] + uniq[i + 1]) * 0.5 for i in range(len(uniq) - 1)]
            else:
                cuts_set: list[float] = []
                for b in range(1, self.max_bins):
                    idx = min(len(uniq) - 1, int(round(b * len(uniq) / self.max_bins)))
                    val = uniq[idx]
                    if not cuts_set or val > cuts_set[-1]:
                        cuts_set.append(val)
                cuts = cuts_set
            thresholds.append(cuts)
            nb = len(cuts)
            bcol = [0] * n
            for i, v in enumerate(col):
                lo, hi = 0, nb
                while lo < hi:
                    mid = (lo + hi) >> 1
                    if v <= cuts[mid]:
                        hi = mid
                    else:
                        lo = mid + 1
                bcol[i] = lo
            col_bins.append(bcol)

        raw = [self.base_score] * n
        y_float = [float(v) for v in y]
        all_indices = list(range(n))
        rng = random.Random(self.seed)
        row_k = int(n * self.subsample) if (n > 1500 and self.subsample < 1.0) else n
        col_k = (
            max(8, int(len(active_features) * self.colsample))
            if (len(active_features) > 15 and self.colsample < 1.0)
            else len(active_features)
        )

        for _ in range(self.n_estimators):
            grads = [0.0] * n
            hess = [0.0] * n
            for i in range(n):
                p = _sigmoid(raw[i])
                grads[i] = p - y_float[i]
                hess[i] = max(p * (1.0 - p), 1e-6)

            tree_rows = rng.sample(all_indices, row_k) if row_k < n else all_indices
            tree_feats = rng.sample(active_features, col_k) if col_k < len(active_features) else active_features

            root_hists = self._build_hists(tree_rows, grads, hess, col_bins, thresholds, tree_feats)
            tree = self._build_node(
                tree_rows,
                depth=0,
                grads=grads,
                hess=hess,
                col_bins=col_bins,
                thresholds=thresholds,
                active_features=tree_feats,
                hists=root_hists,
            )
            self.trees.append(tree)
            lr = self.learning_rate
            for i in range(n):
                raw[i] += lr * self._eval_tree(tree, X[i])

        return self

    @staticmethod
    def _build_hists(
        indices: list[int],
        grads: list[float],
        hess: list[float],
        col_bins: list[list[int]],
        thresholds: list[list[float]],
        active_features: list[int],
    ) -> dict[int, tuple[list[float], list[float]]]:
        hists: dict[int, tuple[list[float], list[float]]] = {}
        for j in active_features:
            nb = len(thresholds[j]) + 1
            hg = [0.0] * nb
            hh = [0.0] * nb
            bcol = col_bins[j]
            for i in indices:
                b = bcol[i]
                hg[b] += grads[i]
                hh[b] += hess[i]
            hists[j] = (hg, hh)
        return hists

    @staticmethod
    def _subtract_hists(
        parent: dict[int, tuple[list[float], list[float]]],
        child: dict[int, tuple[list[float], list[float]]],
    ) -> dict[int, tuple[list[float], list[float]]]:
        out: dict[int, tuple[list[float], list[float]]] = {}
        for j, (pg, ph) in parent.items():
            cg, ch = child[j]
            out[j] = ([a - b for a, b in zip(pg, cg)], [a - b for a, b in zip(ph, ch)])
        return out

    def _build_node(
        self,
        indices: list[int],
        depth: int,
        grads: list[float],
        hess: list[float],
        col_bins: list[list[int]],
        thresholds: list[list[float]],
        active_features: list[int],
        hists: dict[int, tuple[list[float], list[float]]],
    ) -> dict[str, Any]:
        sum_g = 0.0
        sum_h = 0.0
        for i in indices:
            sum_g += grads[i]
            sum_h += hess[i]
        leaf_val = -sum_g / (sum_h + self.reg_lambda)
        if depth >= self.max_depth or sum_h < 2.0 * self.min_child_weight or len(indices) < 2 * int(self.min_child_weight):
            return {"leaf": round(leaf_val, 6)}

        lam = self.reg_lambda
        parent_score = (sum_g * sum_g) / (sum_h + lam)
        best_gain = self.min_gain
        best_feat = -1
        best_bin = -1

        for j in active_features:
            hist_g, hist_h = hists[j]
            nb = len(hist_g)
            gl = 0.0
            hl = 0.0
            for b in range(nb - 1):
                gl += hist_g[b]
                hl += hist_h[b]
                if hl < self.min_child_weight:
                    continue
                hr = sum_h - hl
                if hr < self.min_child_weight:
                    break
                gr = sum_g - gl
                gain = 0.5 * ((gl * gl) / (hl + lam) + (gr * gr) / (hr + lam) - parent_score)
                if gain > best_gain:
                    best_gain = gain
                    best_feat = j
                    best_bin = b

        if best_feat < 0:
            return {"leaf": round(leaf_val, 6)}

        self.feature_gains[best_feat] += best_gain
        bcol = col_bins[best_feat]
        left_idx: list[int] = []
        right_idx: list[int] = []
        for i in indices:
            if bcol[i] <= best_bin:
                left_idx.append(i)
            else:
                right_idx.append(i)

        if not left_idx or not right_idx:
            return {"leaf": round(leaf_val, 6)}

        # Histogram subtraction trick: only scan the smaller child.
        if depth + 1 < self.max_depth:
            if len(left_idx) <= len(right_idx):
                left_hists = self._build_hists(left_idx, grads, hess, col_bins, thresholds, active_features)
                right_hists = self._subtract_hists(hists, left_hists)
            else:
                right_hists = self._build_hists(right_idx, grads, hess, col_bins, thresholds, active_features)
                left_hists = self._subtract_hists(hists, right_hists)
        else:
            left_hists = {}
            right_hists = {}

        return {
            "f": best_feat,
            "t": round(thresholds[best_feat][best_bin], 6),
            "l": self._build_node(left_idx, depth + 1, grads, hess, col_bins, thresholds, active_features, left_hists),
            "r": self._build_node(right_idx, depth + 1, grads, hess, col_bins, thresholds, active_features, right_hists),
        }

    @staticmethod
    def _eval_tree(node: dict[str, Any], row: Sequence[float]) -> float:
        while "leaf" not in node:
            if row[node["f"]] <= node["t"]:
                node = node["l"]
            else:
                node = node["r"]
        return float(node["leaf"])

    def predict_one(self, x: Sequence[float]) -> float:
        if not self.trees:
            return _sigmoid(self.base_score)
        score = self.base_score
        lr = self.learning_rate
        for tree in self.trees:
            score += lr * self._eval_tree(tree, x)
        return _sigmoid(score)

    def predict_many(self, X: Sequence[Sequence[float]]) -> list[float]:
        return [self.predict_one(row) for row in X]

    def top_features(self, feature_names: Sequence[str], k: int = 10) -> list[tuple[str, float]]:
        total = sum(self.feature_gains) or 1.0
        pairs = [
            (name, round(gain / total, 4))
            for name, gain in zip(feature_names, self.feature_gains)
            if gain > 0.0
        ]
        pairs.sort(key=lambda item: item[1], reverse=True)
        return pairs[:k]

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(
                {
                    "type": "gbdt",
                    "n_estimators": self.n_estimators,
                    "learning_rate": self.learning_rate,
                    "max_depth": self.max_depth,
                    "max_bins": self.max_bins,
                    "min_child_weight": self.min_child_weight,
                    "reg_lambda": self.reg_lambda,
                    "min_gain": self.min_gain,
                    "base_score": self.base_score,
                    "trees": self.trees,
                    "feature_gains": [round(g, 4) for g in self.feature_gains],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "GBDTRiskModel":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls(
            n_estimators=payload["n_estimators"],
            learning_rate=payload["learning_rate"],
            max_depth=payload["max_depth"],
            max_bins=payload.get("max_bins", 16),
            min_child_weight=payload.get("min_child_weight", 5.0),
            reg_lambda=payload.get("reg_lambda", 2.0),
            min_gain=payload.get("min_gain", 0.1),
        )
        model.base_score = payload["base_score"]
        model.trees = payload["trees"]
        model.feature_gains = payload.get("feature_gains", [])
        return model


# ------------------------------------------------------------ logistic baseline
@dataclass
class LogisticRiskModel:
    learning_rate: float = 0.25
    epochs: int = 200
    l2: float = 1e-3
    clip: float = 1e-6

    def __post_init__(self) -> None:
        self.weights: list[float] = []
        self.bias: float = 0.0
        self.mean: list[float] = []
        self.scale: list[float] = []

    def fit(self, X: Sequence[Sequence[float]], y: Sequence[int]) -> "LogisticRiskModel":
        if not X:
            raise ValueError("empty training set")
        n, d = len(X), len(X[0])
        self.mean = [sum(row[j] for row in X) / n for j in range(d)]
        self.scale = []
        for j in range(d):
            var = sum((row[j] - self.mean[j]) ** 2 for row in X) / n
            self.scale.append(math.sqrt(var) + 1e-9)
        Z = [[(row[j] - self.mean[j]) / self.scale[j] for j in range(d)] for row in X]

        self.weights = [0.0] * d
        self.bias = 0.0
        positives = sum(y)
        base = positives / n if 0 < positives < n else 0.5
        self.bias = math.log(base / (1 - base))
        for _ in range(self.epochs):
            grad_w = [0.0] * d
            grad_b = 0.0
            for row, target in zip(Z, y):
                p = _sigmoid(sum(w * x for w, x in zip(self.weights, row)) + self.bias)
                err = p - target
                for j in range(d):
                    grad_w[j] += err * row[j]
                grad_b += err
            for j in range(d):
                self.weights[j] -= self.learning_rate * (grad_w[j] / n + self.l2 * self.weights[j])
            self.bias -= self.learning_rate * grad_b / n
        return self

    def predict_one(self, x: Sequence[float]) -> float:
        z = [float(v) for v in x]
        if not self.weights:
            return 0.5
        norm = [(v - m) / s for v, m, s in zip(z, self.mean, self.scale)]
        return _sigmoid(sum(w * v for w, v in zip(self.weights, norm)) + self.bias)

    def predict_many(self, X: Sequence[Sequence[float]]) -> list[float]:
        return [self.predict_one(row) for row in X]

    def save(self, path: str | Path) -> None:
        Path(path).write_text(
            json.dumps(
                {
                    "type": "logistic",
                    "learning_rate": self.learning_rate,
                    "epochs": self.epochs,
                    "l2": self.l2,
                    "weights": self.weights,
                    "bias": self.bias,
                    "mean": self.mean,
                    "scale": self.scale,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, path: str | Path) -> "LogisticRiskModel":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        model = cls(
            learning_rate=payload["learning_rate"],
            epochs=payload["epochs"],
            l2=payload["l2"],
        )
        model.weights = payload["weights"]
        model.bias = payload["bias"]
        model.mean = payload["mean"]
        model.scale = payload["scale"]
        return model


def load_risk_model(path: str | Path):
    """Load either a GBDT or Logistic risk model saved as JSON."""

    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("type") == "gbdt":
        return GBDTRiskModel.load(path)
    return LogisticRiskModel.load(path)


class LightGBMRiskModel:  # pragma: no cover - optional dependency
    """Optional adapter matching the paper configuration (LightGBM + SHAP)."""

    def __init__(self, n_estimators: int = 200, learning_rate: float = 0.05, num_leaves: int = 15) -> None:
        try:
            import lightgbm as lgb  # noqa: F401
        except ImportError as exc:  # pragma: no cover
            raise ImportError("pip install lightgbm to use LightGBMRiskModel") from exc
        self.params = dict(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            num_leaves=num_leaves,
        )
        self._model = None

    def fit(self, X, y) -> "LightGBMRiskModel":  # pragma: no cover
        import lightgbm as lgb

        self._model = lgb.LGBMClassifier(objective="binary", verbose=-1, **self.params)
        self._model.fit(X, y)
        return self

    def predict_one(self, x) -> float:  # pragma: no cover
        return float(self._model.predict_proba([list(x)])[0][1])

    def predict_many(self, X) -> list[float]:  # pragma: no cover
        return [float(p[1]) for p in self._model.predict_proba([list(row) for row in X])]

    def save(self, path: str | Path) -> None:  # pragma: no cover
        raise NotImplementedError("use lightgbm.Booster.save_model for the paper run")

    @classmethod
    def load(cls, path: str | Path) -> "LightGBMRiskModel":  # pragma: no cover
        raise NotImplementedError


class ConstantRiskModel:
    """Fallback used before a risk model has been trained."""

    def __init__(self, value: float = 0.0) -> None:
        self.value = value

    def predict_one(self, x) -> float:
        return self.value

    def predict_many(self, X) -> list[float]:
        return [self.value for _ in X]
