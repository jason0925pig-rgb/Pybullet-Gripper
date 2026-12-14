"""Shared training and scoring for the GUI and offline experiments."""

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from inspect_dataset import FEATURE_COLUMNS


def make_split(
    y: pd.Series, provenance: pd.DataFrame, seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Use one stratified 80/20 split; reject pose-group leakage explicitly."""
    train, validation = train_test_split(
        np.arange(len(y)), test_size=0.2, random_state=seed, stratify=y)
    train_groups = set(provenance.iloc[train].pose_group_id)
    validation_groups = set(provenance.iloc[validation].pose_group_id)
    if train_groups & validation_groups:
        raise ValueError("Pose groups cross the split. A group-aware split is required.")
    return train, validation


def evaluate(y_true, predictions) -> dict:
    """Report binary outcomes with class 1 as successful grasp."""
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, predictions, average="binary", pos_label=1, zero_division=0)
    return {"accuracy": float(accuracy_score(y_true, predictions)),
            "success_precision": float(precision), "success_recall": float(recall),
            "success_f1": float(f1), "tn": int(tn), "fp": int(fp),
            "fn": int(fn), "tp": int(tp)}


def candidates(seed: int = 42, model_family: str = "all", *, pairing=None) -> dict:
    """Build candidate estimators. Historical "all" covers logistic regression and trees."""
    if model_family == "svm":
        return {
            f"svm_C_{value:g}_gamma_{gamma:g}": Pipeline([
                ("scaler", StandardScaler()),
                ("classifier", SVC(kernel="rbf", C=value, gamma=gamma, random_state=seed)),
            ])
            for value in (0.5, 2, 10) for gamma in (0.05, 0.2)
        }
    if model_family == "random_forest":
        return {
            f"forest_depth_{depth}": RandomForestClassifier(
                n_estimators=100, max_depth=depth, min_samples_leaf=5,
                max_features="sqrt", bootstrap=True, random_state=seed, n_jobs=1)
            for depth in [2, 3, 4]
        }
    result = {}
    use_abs_pitch = pairing == "WSG-50/grasp_cylinder"
    prefix = "logistic_abs_pitch" if use_abs_pitch else "logistic"
    for value in [0.1, 1.0, 10.0]:
        steps = []
        if use_abs_pitch:
            # Both tilt directions can fail, so retain signed pitch and add its magnitude.
            steps.append(("features", ColumnTransformer([
                ("pose", "passthrough", FEATURE_COLUMNS),
                ("abs_pitch", FunctionTransformer(np.abs), ["pitch"]),
            ])))
        result[f"{prefix}_C_{value:g}"] = Pipeline(steps + [
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(C=value, max_iter=1000, random_state=seed)),
        ])
    for depth in [2, 3, 4]:
        result[f"tree_depth_{depth}"] = DecisionTreeClassifier(
            max_depth=depth, min_samples_leaf=5, random_state=seed)
    if model_family == "all":
        return result
    if model_family == "logistic_regression":
        return {name: model for name, model in result.items() if name.startswith("logistic_")}
    if model_family == "decision_tree":
        return {name: model for name, model in result.items() if name.startswith("tree_")}
    raise ValueError(f"Unknown model family: {model_family}")


def compare_candidates(
    X: pd.DataFrame, y: pd.Series, provenance: pd.DataFrame,
    seed: int = 42, model_family: str = "all", *, pairing=None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Rank on training folds only. Return scores, ranking, fold IDs and predictions."""
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    if y.value_counts().min() < 5 or set(y) != {0, 1}:
        raise ValueError("Five-fold classification requires at least five rows per class.")
    splits = list(splitter.split(X, y))
    assignment = provenance.reset_index(drop=True).copy()
    assignment["cv_validation_fold"] = 0
    for fold, (train, validation) in enumerate(splits, 1):
        if set(assignment.iloc[train].pose_group_id) & set(assignment.iloc[validation].pose_group_id):
            raise ValueError("Pose groups cross CV folds; a group-aware splitter is required.")
        assignment.loc[validation, "cv_validation_fold"] = fold
    score_rows, prediction_rows = [], []
    models = candidates(seed, model_family, pairing=pairing)
    for name, prototype in models.items():
        for fold, (train, validation) in enumerate(splits, 1):
            model = clone(prototype)
            model.fit(X.iloc[train], y.iloc[train])
            prediction = model.predict(X.iloc[validation])
            train_prediction = model.predict(X.iloc[train])
            train_accuracy = float(np.mean(train_prediction == y.iloc[train].to_numpy()))
            score_rows.append({"candidate": name, "fold": fold,
                               "training_rows": len(train), "cv_validation_rows": len(validation),
                               "training_accuracy": train_accuracy,
                               **evaluate(y.iloc[validation], prediction)})
            rows = assignment.iloc[validation].copy()
            rows["candidate"] = name
            rows["actual_success"] = y.iloc[validation].to_numpy()
            rows["prediction"] = prediction
            prediction_rows.append(rows)
    scores = pd.DataFrame(score_rows)
    summary_rows = []
    for order, name in enumerate(models):
        subset = scores.loc[scores.candidate == name]
        summary_rows.append({"candidate": name, "declaration_order": order,
                             "mean_accuracy": float(subset.accuracy.mean()),
                             "std_accuracy": float(subset.accuracy.std(ddof=0)),
                             "mean_training_accuracy": float(subset.training_accuracy.mean()),
                             "mean_success_precision": float(subset.success_precision.mean()),
                             "mean_success_recall": float(subset.success_recall.mean()),
                             "mean_success_f1": float(subset.success_f1.mean())})
    summary = pd.DataFrame(summary_rows).sort_values(
        ["mean_accuracy", "declaration_order"], ascending=[False, True]).reset_index(drop=True)
    return scores, summary, assignment, pd.concat(prediction_rows, ignore_index=True)
