"""Self-contained MVC ML training and unseen PyBullet simulation testing service."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.model.entities import MLModelRecord, new_uuid, utc_now_iso
from src.model.ml_interface import BaseGraspClassifier, MLTrainingResult
from src.model.simulator import GraspSimulator
from src.utils.config import AppConfig
from src.utils.exceptions import ValidationError


FEATURE_COLUMNS: list[str] = ["x", "y", "z", "roll", "pitch", "yaw"]

MODELS: dict[str, str] = {
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "svm": "RBF SVM",
}

DATASET_CHOICES: tuple[tuple[str, str], ...] = (
    ("sqlite:kuka_pr2:cube_small", "KUKA iiwa + PR2 Gripper · Cube"),
    ("sqlite:kuka_pr2:grasp_cylinder", "KUKA iiwa + PR2 Gripper · Cylinder"),
    ("sqlite:kuka_leap:cube_small", "KUKA iiwa + LEAP Hand · Cube"),
    ("sqlite:kuka_leap:grasp_cylinder", "KUKA iiwa + LEAP Hand · Cylinder"),
)
_VALID_DATASET_KEYS: frozenset[str] = frozenset(key for key, _ in DATASET_CHOICES)


def _pose_groups(
    records: pd.DataFrame,
    position_tolerance: float = 0.001,
    angle_tolerance: float = float(np.pi / 180.0),
) -> list[str]:
    """Group nearby 6D poses via translation and quaternion angular distance."""
    xyz = records[["x", "y", "z"]].to_numpy(dtype=float)
    roll, pitch, yaw = (records[["roll", "pitch", "yaw"]].to_numpy(dtype=float) / 2.0).T
    cr, cp, cy = np.cos(roll), np.cos(pitch), np.cos(yaw)
    sr, sp, sy = np.sin(roll), np.sin(pitch), np.sin(yaw)
    quats = np.column_stack(
        [
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        ]
    )
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    parents = list(range(len(records)))

    def find(i: int) -> int:
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for i in range(1, len(records)):
        dists = np.linalg.norm(xyz[:i] - xyz[i], axis=1)
        for j in np.flatnonzero(dists <= position_tolerance):
            angle = float(2.0 * np.arccos(np.clip(abs(float(np.dot(quats[i], quats[j]))), 0.0, 1.0)))
            if angle <= angle_tolerance + 1e-12:
                parents[find(i)] = find(int(j))

    names: dict[int, str] = {}
    groups: list[str] = []
    for i in range(len(records)):
        rep = find(i)
        if rep not in names:
            names[rep] = f"pose_group_{len(names) + 1:04d}"
        groups.append(names[rep])
    return groups


def _balanced_indices(records: pd.DataFrame, per_class: int, seed: int) -> np.ndarray:
    """Sample equal counts of class 0 and class 1 without replacement."""
    rng = np.random.default_rng(seed)
    selected: list[int] = []
    labels = records["success"].to_numpy()
    for label in (0, 1):
        pool = np.flatnonzero(labels == label)
        if len(pool) < per_class:
            raise ValidationError(f"Insufficient class {label} samples: {len(pool)} < {per_class}")
        selected.extend(rng.choice(pool, size=per_class, replace=False).tolist())
    return rng.permutation(selected)


def _evaluate_binary(y_true: Any, predictions: Any) -> dict[str, Any]:
    """Compute binary accuracy, precision, recall, F1, and confusion counts."""
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, predictions, average="binary", pos_label=1, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(y_true, predictions)),
        "success_precision": float(precision),
        "success_recall": float(recall),
        "success_f1": float(f1),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def _build_candidates(seed: int = 42, model_family: str = "random_forest") -> dict[str, Any]:
    """Build candidate estimators matching the team CV search specifications."""
    if model_family == "random_forest":
        return {
            f"forest_depth_{depth}": RandomForestClassifier(
                n_estimators=100,
                max_depth=depth,
                min_samples_leaf=5,
                max_features="sqrt",
                bootstrap=True,
                random_state=seed,
                n_jobs=1,
            )
            for depth in (2, 3, 4)
        }
    if model_family == "logistic_regression":
        return {
            f"logistic_C_{value:g}": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("classifier", LogisticRegression(C=value, max_iter=1000, random_state=seed)),
                ]
            )
            for value in (0.1, 1.0, 10.0)
        }
    if model_family == "svm":
        return {
            f"svm_C_{value:g}_gamma_{gamma:g}": Pipeline(
                [
                    ("scaler", StandardScaler()),
                    ("classifier", SVC(kernel="rbf", C=value, gamma=gamma, random_state=seed)),
                ]
            )
            for value in (0.5, 2, 10)
            for gamma in (0.05, 0.2)
        }
    if model_family == "decision_tree":
        return {
            f"tree_depth_{depth}": DecisionTreeClassifier(
                max_depth=depth,
                min_samples_leaf=5,
                random_state=seed,
            )
            for depth in (2, 3, 4)
        }
    raise ValidationError(f"Unsupported ML algorithm '{model_family}'.")


def _select_best_candidate_cv(
    X: pd.DataFrame,
    y: pd.Series,
    provenance: pd.DataFrame,
    seed: int,
    model_family: str,
) -> tuple[str, float]:
    """Rank candidates via stratified 5-fold CV on training folds only."""
    if int(y.value_counts().min()) < 5 or set(y) != {0, 1}:
        raise ValidationError("Five-fold CV requires at least five rows per class in the training split.")
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    splits = list(splitter.split(X, y))
    for train_idx, val_idx in splits:
        if set(provenance.iloc[train_idx]["pose_group_id"]) & set(provenance.iloc[val_idx]["pose_group_id"]):
            raise ValidationError("Near-identical pose groups crossed CV folds.")

    prototypes = _build_candidates(seed=seed, model_family=model_family)
    best_name = ""
    best_acc = -1.0
    for name, proto in prototypes.items():
        fold_accs: list[float] = []
        for train_idx, val_idx in splits:
            model = clone(proto)
            model.fit(X.iloc[train_idx], y.iloc[train_idx])
            pred = model.predict(X.iloc[val_idx])
            fold_accs.append(float(accuracy_score(y.iloc[val_idx], pred)))
        mean_acc = float(np.mean(fold_accs))
        if mean_acc > best_acc + 1e-12:
            best_acc = mean_acc
            best_name = name
    return best_name, best_acc


def _clean_and_dedupe_poses(dataset: pd.DataFrame) -> tuple[pd.DataFrame, int, int, int, int]:
    """Validate finite 6D pose rows, compute raw counts, and deduplicate near-identical pose groups."""
    required_cols = FEATURE_COLUMNS + ["success"]
    if not set(required_cols).issubset(dataset.columns):
        raise ValidationError(f"Training dataset must contain columns: {required_cols}")
    if dataset.empty:
        raise ValidationError("No grasp records found for the selected dataset.")

    clean = dataset[required_cols].dropna().copy()
    for col in FEATURE_COLUMNS:
        clean[col] = clean[col].astype(float)
    clean["success"] = clean["success"].astype(int)
    if not np.isfinite(clean.to_numpy(dtype=float)).all():
        raise ValidationError("Dataset contains non-finite numeric values.")
    if not clean["success"].isin([0, 1]).all():
        raise ValidationError("Dataset labels must be binary (0 or 1).")

    raw_neg = int((clean["success"] == 0).sum())
    raw_pos = int((clean["success"] == 1).sum())
    clean["pose_group_id"] = _pose_groups(clean)
    deduped = clean.drop_duplicates(subset=["pose_group_id"], keep="first").reset_index(drop=True)
    unique_neg = int((deduped["success"] == 0).sum())
    unique_pos = int((deduped["success"] == 1).sum())
    return deduped, raw_pos, raw_neg, unique_pos, unique_neg


class GraspMLClassifier(BaseGraspClassifier):
    """Concrete BaseGraspClassifier implementing pose-group deduplicated 5-fold CV & holdout evaluation."""

    MIN_SAMPLES_PER_CLASS = 120
    MAX_BALANCED_PER_CLASS = 1000

    def __init__(self, algorithm: str = "random_forest", pairing: str = "kuka_pr2/cube_small") -> None:
        self.algorithm = algorithm
        self.pairing = pairing
        self.estimator: Any = None
        self.selected_candidate: str = ""
        self.cv_accuracy: float = 0.0
        self.training_rows: int = 0
        self.validation_rows: int = 0
        self.class_counts: dict[str, int] = {"0": 0, "1": 0}
        self.classifier_params: dict[str, Any] = {}
        self.validation_metrics: dict[str, Any] = {}

    def train(self, dataset: pd.DataFrame, **hyperparameters: Any) -> MLTrainingResult:
        """Balance SQLite pose DataFrame cleanly, prevent pose-group leakage, and fit CV winner."""
        seed = int(hyperparameters.get("seed", 42))
        algorithm = str(hyperparameters.get("algorithm", self.algorithm))
        pairing = str(hyperparameters.get("pairing", self.pairing))

        if algorithm not in MODELS:
            raise ValidationError(f"Unsupported ML algorithm '{algorithm}'. Choose from: {sorted(MODELS)}")

        deduped, pos_count, neg_count, d_pos, d_neg = _clean_and_dedupe_poses(dataset)
        if min(neg_count, pos_count) < self.MIN_SAMPLES_PER_CLASS:
            missing_pos = max(0, self.MIN_SAMPLES_PER_CLASS - pos_count)
            missing_neg = max(0, self.MIN_SAMPLES_PER_CLASS - neg_count)
            raise ValidationError(
                f"Insufficient valid data to train model: require at least {self.MIN_SAMPLES_PER_CLASS} "
                f"successful and {self.MIN_SAMPLES_PER_CLASS} failed valid grasps "
                f"(currently Success={pos_count}, Failed={neg_count}; "
                f"missing {missing_pos} Success and {missing_neg} Failed)."
            )

        per_class = min(d_neg, d_pos, self.MAX_BALANCED_PER_CLASS)
        if per_class < self.MIN_SAMPLES_PER_CLASS:
            raise ValidationError(
                f"Insufficient distinct valid poses: only {d_pos} unique success / {d_neg} unique failure "
                f"pose groups exist (require at least {self.MIN_SAMPLES_PER_CLASS} successful and "
                f"{self.MIN_SAMPLES_PER_CLASS} failed distinct poses to train)."
            )

        chosen_idx = _balanced_indices(deduped, per_class=per_class, seed=seed)
        chosen = deduped.iloc[chosen_idx].reset_index(drop=True)

        X = chosen[FEATURE_COLUMNS].copy()
        y = chosen["success"].copy()
        provenance = chosen[["pose_group_id"]].copy()

        train_idx, held_idx = train_test_split(
            np.arange(len(y)), test_size=0.2, random_state=seed, stratify=y
        )
        if set(provenance.iloc[train_idx]["pose_group_id"]) & set(provenance.iloc[held_idx]["pose_group_id"]):
            raise ValidationError("Pose groups cross train/validation split.")
        train_idx.sort()

        train_X, train_y = X.iloc[train_idx], y.iloc[train_idx]
        candidate, cv_acc = _select_best_candidate_cv(
            train_X, train_y, provenance.iloc[train_idx], seed=seed, model_family=algorithm
        )
        estimator = _build_candidates(seed=seed, model_family=algorithm)[candidate]
        if algorithm == "svm":
            # Enable calibrated probabilities only on the selected CV winner for inference.
            estimator.set_params(classifier__probability=True)
        estimator.fit(train_X, train_y)
        val_scores = _evaluate_binary(y.iloc[held_idx], estimator.predict(X.iloc[held_idx]))

        self.algorithm = algorithm
        self.pairing = pairing
        self.estimator = estimator
        self.selected_candidate = candidate
        self.cv_accuracy = cv_acc
        self.training_rows = len(train_idx)
        self.validation_rows = len(held_idx)
        self.class_counts = {"0": per_class, "1": per_class}
        self.validation_metrics = val_scores
        classifier = getattr(estimator, "named_steps", {}).get("classifier", estimator)
        self.classifier_params = {
            k: v
            for k, v in classifier.get_params(deep=False).items()
            if isinstance(v, (int, float, str, bool, type(None)))
        }

        return MLTrainingResult(
            model_name=f"{MODELS[algorithm]} ({candidate})",
            algorithm=algorithm,
            train_samples=len(chosen),
            validation_accuracy=float(val_scores["accuracy"]),
            metrics={
                "candidate": candidate,
                "cv_accuracy": cv_acc,
                "training_rows": self.training_rows,
                "validation_rows": self.validation_rows,
                "class_counts": self.class_counts,
                "validation_metrics": val_scores,
            },
        )

    def predict(self, poses: pd.DataFrame) -> list[int]:
        """Predict binary grasp success labels for candidate 6D pose rows."""
        if self.estimator is None:
            raise ValidationError("Classifier has not been trained or loaded yet.")
        pose_df = poses[FEATURE_COLUMNS]
        return [int(val) for val in self.estimator.predict(pose_df)]


class GraspMLService:
    """Service coordinating SQLite training, checkpoint persistence, and unseen PyBullet testing."""

    def __init__(self, config: AppConfig, simulator: GraspSimulator | None = None) -> None:
        self.config = config
        self.simulator = simulator or GraspSimulator()

    @property
    def models_dir(self) -> Path:
        return self.config.db_path.parent / "ml_models"

    @staticmethod
    def list_algorithms() -> list[tuple[str, str]]:
        """Return [(model_id, display_name)] for classifier selection."""
        return [(key, label) for key, label in MODELS.items()]

    @staticmethod
    def list_datasets() -> list[tuple[str, str]]:
        """Return dataset selector identifiers and display labels."""
        return list(DATASET_CHOICES)

    @staticmethod
    def parse_dataset_key(dataset_key: str) -> tuple[str, str]:
        """Parse dataset key into one of the 4 supported (gripper_type, object_type) pairings."""
        if dataset_key not in _VALID_DATASET_KEYS:
            raise ValidationError(
                f"Unsupported dataset selector: {dataset_key}. "
                "Please choose one of the 4 KUKA+Gripper / Object pairings."
            )
        _, gripper_type, object_type = dataset_key.split(":")
        return gripper_type, object_type

    def inspect_dataset(self, dataset_key: str, sqlite_df: pd.DataFrame) -> dict[str, Any]:
        """Inspect deduplicated unique sample readiness and class balance in SQLite."""
        g_type, o_type = self.parse_dataset_key(dataset_key)
        if sqlite_df.empty:
            raw_pos = raw_neg = pos = neg = dup_count = 0
        else:
            deduped, raw_pos, raw_neg, pos, neg = _clean_and_dedupe_poses(sqlite_df)
            dup_count = max(0, len(sqlite_df) - len(deduped))
        req = GraspMLClassifier.MIN_SAMPLES_PER_CLASS
        ready = min(pos, neg) >= req
        missing_pos = max(0, req - pos)
        missing_neg = max(0, req - neg)
        pair_txt = f"{g_type} + {o_type}"
        dup_note = f"; {dup_count} duplicate poses skipped" if dup_count > 0 else ""
        if ready:
            msg = f"{pair_txt}: {len(sqlite_df)} rows (Unique Success={pos}, Unique Failed={neg}{dup_note}) — Ready to train"
        elif min(raw_pos, raw_neg) >= req:
            msg = (
                f"{pair_txt}: {len(sqlite_df)} rows (Unique Success={pos}, Unique Failed={neg}{dup_note}) — "
                f"Insufficient unique poses: need >= {req} each "
                f"(missing {missing_pos} Success, {missing_neg} Failed; try a different Random Seed)"
            )
        else:
            msg = (
                f"{pair_txt}: {len(sqlite_df)} rows (Unique Success={pos}, Unique Failed={neg}{dup_note}) — "
                f"Insufficient data: need >= {req} each (missing {missing_pos} Success, {missing_neg} Failed)"
            )
        return {
            "pairing": pair_txt,
            "total_rows": len(sqlite_df),
            "success_count": pos,
            "failure_count": neg,
            "raw_success_count": raw_pos,
            "raw_failure_count": raw_neg,
            "required_per_class": req,
            "ready": ready,
            "message": msg,
        }

    def train_from_sqlite(
        self,
        user_id: str,
        df: pd.DataFrame,
        algorithm_id: str,
        gripper_type: str | None = None,
        object_type: str | None = None,
        seed: int = 42,
    ) -> MLModelRecord:
        """Train classifier with 5-fold CV on balanced SQLite records and save local checkpoint."""
        g_type = gripper_type or "kuka_pr2"
        o_type = object_type or "cube_small"
        pairing = f"{g_type}/{o_type}"

        clf = GraspMLClassifier(algorithm=algorithm_id, pairing=pairing)
        result = clf.train(df, algorithm=algorithm_id, pairing=pairing, seed=seed)

        model_uuid = new_uuid()
        self.models_dir.mkdir(parents=True, exist_ok=True)
        model_folder = self.models_dir / model_uuid
        model_folder.mkdir(parents=True, exist_ok=True)
        artifact_path = model_folder / "selected_training_model.joblib"

        with TemporaryDirectory(dir=self.models_dir) as tmp_dir:
            tmp_path = Path(tmp_dir) / "selected_training_model.joblib"
            joblib.dump(
                {
                    "estimator": clf.estimator,
                    "candidate": clf.selected_candidate,
                    "pairing": pairing,
                    "gripper_type": g_type,
                    "object_type": o_type,
                    "feature_columns": FEATURE_COLUMNS,
                },
                tmp_path,
            )
            tmp_path.replace(artifact_path)

        display_algo = MODELS[algorithm_id]
        metrics = {
            "source_mode": "sqlite",
            "model_run_id": model_uuid,
            "candidate": clf.selected_candidate,
            "pairing": pairing,
            "cv_accuracy": clf.cv_accuracy,
            "training_rows": clf.training_rows,
            "validation_rows": clf.validation_rows,
            "class_counts": clf.class_counts,
            "validation_metrics": clf.validation_metrics,
            "classifier_params": clf.classifier_params,
            "artifact_path": str(artifact_path),
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "test_history": [],
        }
        return MLModelRecord(
            id=model_uuid,
            user_id=user_id,
            model_name=f"{display_algo} · {clf.selected_candidate}",
            algorithm=algorithm_id,
            gripper_type=g_type,
            object_type=o_type,
            train_samples=result.train_samples,
            validation_accuracy=result.validation_accuracy,
            metrics_json=metrics,
            created_at=utc_now_iso(),
        )

    @staticmethod
    def has_local_checkpoint(model: MLModelRecord) -> bool:
        """Return True if the serialized estimator file exists on this machine."""
        artifact_str = str((model.metrics_json or {}).get("artifact_path") or "")
        return bool(artifact_str and Path(artifact_str).is_file())

    def test_model_record(self, model: MLModelRecord, n_trials: int = 10) -> tuple[MLModelRecord, dict[str, Any]]:
        """Execute >= 10 unseen PyBullet grasps, predicting before closure, and record history."""
        if not isinstance(n_trials, int) or isinstance(n_trials, bool) or n_trials < 10:
            raise ValidationError("Independent test requires at least 10 unseen grasp trials.")
        meta = dict(model.metrics_json or {})
        artifact_path = Path(str(meta.get("artifact_path") or ""))
        if not artifact_path.is_file():
            raise ValidationError(
                "Model weights checkpoint is stored locally on the machine that trained it; "
                "please retrain on this device to run PyBullet inference."
            )

        bundle = joblib.load(artifact_path)
        estimator = bundle["estimator"]
        g_type = str(bundle.get("gripper_type") or model.gripper_type)
        o_type = str(bundle.get("object_type") or model.object_type)
        classes = list(estimator.classes_)
        pos_idx = classes.index(1)

        def predict_pre_closure(features: tuple[float, float, float, float, float, float]) -> tuple[int, float]:
            pose_df = pd.DataFrame([list(features)], columns=FEATURE_COLUMNS)
            pred = int(estimator.predict(pose_df)[0])
            prob = (
                float(estimator.predict_proba(pose_df)[0, pos_idx])
                if hasattr(estimator, "predict_proba")
                else float(pred)
            )
            return pred, prob

        seed = (1 << 30) + secrets.randbits(30)
        trials = self.simulator.evaluate_with_predictor(
            user_id=model.user_id,
            gripper_type=g_type,
            object_type=o_type,
            n_trials=int(n_trials),
            seed=seed,
            predict_fn=predict_pre_closure,
        )
        y_true = [t["actual_success"] for t in trials]
        y_pred = [t["prediction"] for t in trials]
        eval_metrics = _evaluate_binary(y_true, y_pred)
        phys_rate = sum(y_true) / len(y_true) if y_true else 0.0
        summary_entry = {
            "seed": seed,
            "n_trials": len(trials),
            "accuracy": float(eval_metrics["accuracy"]),
            "physical_grasp_success_rate": float(phys_rate),
            "metrics": eval_metrics,
            "tested_at": datetime.now(timezone.utc).isoformat(),
        }

        history = list(meta.get("test_history") or [])
        history.append(summary_entry)
        meta["test_history"] = history
        meta["latest_test_accuracy"] = summary_entry["accuracy"]

        updated = MLModelRecord(
            id=model.id,
            user_id=model.user_id,
            model_name=model.model_name,
            algorithm=model.algorithm,
            gripper_type=model.gripper_type,
            object_type=model.object_type,
            train_samples=model.train_samples,
            validation_accuracy=model.validation_accuracy,
            metrics_json=meta,
            created_at=model.created_at,
            synced=0,
            owner_email=model.owner_email,
        )
        return updated, {
            "model_id": updated.id,
            "model_name": updated.model_name,
            "seed": summary_entry["seed"],
            "n_trials": summary_entry["n_trials"],
            "accuracy": summary_entry["accuracy"],
            "physical_grasp_success_rate": summary_entry["physical_grasp_success_rate"],
            "trials": trials,
        }
