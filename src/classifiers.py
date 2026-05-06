from __future__ import annotations
import numpy as np
from dataclasses import dataclass

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    ExtraTreesClassifier, VotingClassifier,
)
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import CalibratedClassifierCV
import xgboost as xgb
import lightgbm as lgb


CLASSIFIER_NAMES = [
    "logreg", "random_forest", "extra_trees", "gbdt",
    "mlp", "svm", "xgboost", "lightgbm", "two_stage_xgb",
]


def build_classifier(name: str, class_weights: dict | None = None):
    cw = class_weights or "balanced"
    if name == "logreg":
        return Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=3000, C=1.0, solver="lbfgs",
                                       class_weight=cw)),
        ])
    elif name == "random_forest":
        return RandomForestClassifier(n_estimators=300, max_depth=None,
                                       random_state=42, class_weight=cw,
                                       min_samples_leaf=2)
    elif name == "extra_trees":
        return ExtraTreesClassifier(n_estimators=300, max_depth=None,
                                    random_state=42, class_weight=cw,
                                    min_samples_leaf=2)
    elif name == "gbdt":
        return GradientBoostingClassifier(n_estimators=300, max_depth=4,
                                           learning_rate=0.05, subsample=0.8,
                                           random_state=42)
    elif name == "mlp":
        return Pipeline([
            ("scale", StandardScaler()),
            ("clf", MLPClassifier(hidden_layer_sizes=(128, 64, 32), max_iter=800,
                                   random_state=42, early_stopping=True,
                                   learning_rate="adaptive")),
        ])
    elif name == "svm":
        return Pipeline([
            ("scale", StandardScaler()),
            ("clf", CalibratedClassifierCV(
                SVC(kernel="rbf", C=10.0, class_weight=cw), cv=3)),
        ])
    elif name == "xgboost":
        return xgb.XGBClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric="mlogloss", random_state=42, verbosity=0,
        )
    elif name == "lightgbm":
        return lgb.LGBMClassifier(
            n_estimators=400, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            random_state=42, verbose=-1, class_weight=cw,
        )
    elif name == "two_stage_xgb":
        return TwoStageClassifier()
    raise ValueError(f"Unknown classifier: {name}")


# ── Two-stage classifier ────────────────────────────────────────────────────────
class TwoStageClassifier:
    """
    Stage 1: binary – does retrieval help? (oracle k > 0)
    Stage 2: given retrieval helps, which k? (predict best k > 0)
    At prediction time, if P(retrieval helps) > threshold, use stage-2 k,
    else use k=0.
    """
    def __init__(self, threshold: float = 0.40):
        self.threshold = threshold
        self.stage1 = Pipeline([
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(max_iter=3000, C=2.0, class_weight="balanced")),
        ])
        self.stage2 = xgb.XGBClassifier(
            n_estimators=300, max_depth=5, learning_rate=0.05,
            eval_metric="mlogloss", random_state=42, verbosity=0,
        )
        self.stage2_label_map: dict = {}
        self.stage2_inv_map:   dict = {}

    def fit(self, x: np.ndarray, y: np.ndarray):
        # Stage 1: binary (0 = no retrieval, 1 = retrieval needed)
        y_bin = (y > 0).astype(int)
        self.stage1.fit(x, y_bin)

        # Stage 2: only on retrieval-needed examples
        mask = y > 0
        if mask.sum() >= 5:
            x2 = x[mask]
            y2 = y[mask]
            labels = sorted(set(y2.tolist()))
            self.stage2_label_map = {a: i for i, a in enumerate(labels)}
            self.stage2_inv_map   = {i: a for a, i in self.stage2_label_map.items()}
            y2_mapped = np.array([self.stage2_label_map[v] for v in y2])
            self.stage2.fit(x2, y2_mapped)
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        prob_retrieve = self.stage1.predict_proba(x)[:, 1]
        preds = np.zeros(len(x), dtype=np.int64)
        needs_retrieval = prob_retrieve >= self.threshold
        if needs_retrieval.any() and self.stage2_inv_map:
            x2 = x[needs_retrieval]
            mapped = self.stage2.predict(x2)
            preds[needs_retrieval] = np.array(
                [self.stage2_inv_map.get(int(m), 1) for m in mapped])
        return preds


def features_to_matrix(feature_dicts: list[dict]) -> np.ndarray:
    keys = sorted(feature_dicts[0].keys())
    return np.array([[fd[k] for k in keys] for fd in feature_dicts], dtype=np.float32)


@dataclass
class ClassifierResult:
    name: str
    train_acc: float
    val_acc: float
    val_em: float
    val_avg_k: float
    model: object


def train_and_eval_all(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    val_em_by_action: list[dict],
    actions: list[int],
) -> list[ClassifierResult]:
    results = []
    for name in CLASSIFIER_NAMES:
        try:
            clf = build_classifier(name)
            if name == "two_stage_xgb":
                clf.fit(x_train, y_train)
                y_val_pred = clf.predict(x_val)
                train_pred = clf.predict(x_train)
            else:
                lmap = {a: i for i, a in enumerate(sorted(set(y_train.tolist())))}
                imap = {i: a for a, i in lmap.items()}
                y_tr_m = np.array([lmap[v] for v in y_train])
                clf.fit(x_train, y_tr_m)
                y_val_pred = np.array([imap[int(p)] for p in clf.predict(x_val)])
                train_pred = np.array([imap[int(p)] for p in clf.predict(x_train)])

            train_acc = float(np.mean(train_pred == y_train))
            val_acc   = float(np.mean(y_val_pred == y_val))
            em_list   = [em_dict.get(int(pk), 0.0)
                         for pk, em_dict in zip(y_val_pred, val_em_by_action)]
            results.append(ClassifierResult(
                name=name, train_acc=train_acc, val_acc=val_acc,
                val_em=float(np.mean(em_list)),
                val_avg_k=float(np.mean(y_val_pred.astype(float))),
                model=clf,
            ))
            print(f"  {name:20s}: val_acc={val_acc:.3f}  val_em={float(np.mean(em_list)):.3f}  avg_k={float(np.mean(y_val_pred.astype(float))):.2f}")
        except Exception as exc:
            print(f"  {name:20s}: FAILED ({exc})")
    return results


def retrain_best(name: str, x_all: np.ndarray, y_all: np.ndarray):
    if name == "two_stage_xgb":
        clf = build_classifier(name)
        clf.fit(x_all, y_all)
        return clf, {}, {}
    lmap = {a: i for i, a in enumerate(sorted(set(y_all.tolist())))}
    imap = {i: a for a, i in lmap.items()}
    clf = build_classifier(name)
    clf.fit(x_all, np.array([lmap[v] for v in y_all]))
    return clf, lmap, imap


def predict_actions(clf, inv_map: dict, x: np.ndarray) -> list[int]:
    if isinstance(clf, TwoStageClassifier):
        return [int(p) for p in clf.predict(x)]
    preds_mapped = clf.predict(x)
    return [inv_map[int(p)] for p in preds_mapped]
