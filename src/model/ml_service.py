"""Unified ML training and unseen simulation testing service integrating ml_api and ml_training."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import secrets
import sys
from tempfile import TemporaryDirectory
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.model.entities import MLModelRecord, new_uuid, utc_now_iso
from src.model.ml_interface import BaseGraspClassifier, MLTrainingResult
from src.model.simulator import GraspSimulator
from src.utils.config import AppConfig, PROJECT_ROOT
from src.utils.exceptions import ValidationError

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import ml_api
import ml_training
from inspect_dataset import FEATURE_COLUMNS
from prepare_dataset import balanced_indices, pose_groups


DATASET_CHOICES: tuple[tuple[str, str], ...] = (
    ("sqlite:kuka_pr2:cube_small", "My SQLite Grasps — KUKA iiwa + PR2 / Cube"),
    ("sqlite:kuka_leap:grasp_cylinder", "My SQLite Grasps — KUKA iiwa + LEAP / Cylinder"),
    ("sqlite:kuka_pr2:grasp_cylinder", "My SQLite Grasps — KUKA iiwa + PR2 / Cylinder"),
    ("sqlite:kuka_leap:cube_small", "My SQLite Grasps — KUKA iiwa + LEAP / Cube"),
    ("sqlite:all", "My SQLite Grasps — All Saved Grasps"),
    ("ml_api:integration_v1/pr2/balanced", "Reference Cohort — PR2 / Cube (240 balanced)"),
    ("ml_api:integration_v1/wsg/balanced", "Reference Cohort — WSG-50 / Cylinder (240 balanced)"),
)


class GraspMLClassifier(BaseGraspClassifier):
    """Concrete BaseGraspClassifier powered by teammate ml_training & prepare_dataset pipelines."""

    MIN_SAMPLES_PER_CLASS = 10
    MAX_BALANCED_PER_CLASS = 120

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

        required_cols = FEATURE_COLUMNS + ["success"]
        if not set(required_cols).issubset(dataset.columns):
            raise ValidationError(f"Training dataset must contain columns: {required_cols}")
        if dataset.empty:
            raise ValidationError("No grasp records found in SQLite for the selected configuration.")

        clean = dataset[required_cols].dropna().copy()
        for col in FEATURE_COLUMNS:
            clean[col] = clean[col].astype(float)
        clean["success"] = clean["success"].astype(int)
        if not np.isfinite(clean.to_numpy(dtype=float)).all():
            raise ValidationError("Dataset contains non-finite numeric values.")
        if not clean["success"].isin([0, 1]).all():
            raise ValidationError("Dataset labels must be binary (0 or 1).")

        neg_count = int((clean["success"] == 0).sum())
        pos_count = int((clean["success"] == 1).sum())
        min_count = min(neg_count, pos_count)
        if min_count < self.MIN_SAMPLES_PER_CLASS:
            raise ValidationError(
                f"Need at least {self.MIN_SAMPLES_PER_CLASS} successful and "
                f"{self.MIN_SAMPLES_PER_CLASS} failed grasps in SQLite to run stratified 5-fold CV "
                f"(currently Success={pos_count}, Failed={neg_count}).\n\n"
                "Collect more grasps in Simulation or select one of the Reference Cohorts."
            )

        # Deduplicate near-identical poses cleanly so train/val split never leaks pose groups
        groups, _ = pose_groups(clean)
        clean["pose_group_id"] = groups
        deduped = clean.drop_duplicates(subset=["pose_group_id"], keep="first").reset_index(drop=True)
        d_neg = int((deduped["success"] == 0).sum())
        d_pos = int((deduped["success"] == 1).sum())
        per_class = min(d_neg, d_pos, self.MAX_BALANCED_PER_CLASS)
        if per_class < self.MIN_SAMPLES_PER_CLASS:
            raise ValidationError(
                f"Only {d_pos} unique success / {d_neg} unique failure pose groups exist "
                f"(need at least {self.MIN_SAMPLES_PER_CLASS} distinct poses per class)."
            )

        chosen_idx = balanced_indices(deduped, per_class=per_class, seed=seed)
        chosen = deduped.iloc[chosen_idx].reset_index(drop=True)

        X = chosen[FEATURE_COLUMNS].copy()
        y = chosen["success"].copy()
        provenance = chosen[["pose_group_id"]].copy()

        train_idx, held_idx = ml_training.make_split(y, provenance, seed=seed)
        train_idx.sort()
        train_X, train_y = X.iloc[train_idx], y.iloc[train_idx]

        valid_families = {opt["model_id"] for opt in ml_api.list_models()}
        if algorithm not in valid_families:
            raise ValidationError(f"Unsupported ML algorithm '{algorithm}'. Choose from: {sorted(valid_families)}")

        ml_pairing = "PR2/cube_small" if "pr2" in pairing.lower() else pairing
        _, ranking, _, _ = ml_training.compare_candidates(
            train_X,
            train_y,
            provenance.iloc[train_idx],
            seed=seed,
            model_family=algorithm,
            pairing=ml_pairing,
        )
        candidate = str(ranking.iloc[0].candidate)
        cv_acc = float(ranking.iloc[0].mean_accuracy)
        estimator = ml_training.candidates(
            seed=seed, model_family=algorithm, pairing=ml_pairing
        )[candidate].fit(train_X, train_y)
        val_scores = ml_training.evaluate(y.iloc[held_idx], estimator.predict(X.iloc[held_idx]))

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
            k: v for k, v in classifier.get_params(deep=False).items() if isinstance(v, (int, float, str, bool, type(None)))
        }

        return MLTrainingResult(
            model_name=f"{ml_api.MODELS[algorithm]} ({candidate})",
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

    def predict_with_probabilities(self, poses: pd.DataFrame) -> tuple[list[int], list[float]]:
        """Predict binary labels along with probability for class 1 (success)."""
        if self.estimator is None:
            raise ValidationError("Classifier has not been trained or loaded yet.")
        pose_df = poses[FEATURE_COLUMNS]
        preds = [int(val) for val in self.estimator.predict(pose_df)]
        if hasattr(self.estimator, "predict_proba"):
            classes = list(self.estimator.classes_)
            pos_idx = classes.index(1)
            probs = [float(p_row[pos_idx]) for p_row in self.estimator.predict_proba(pose_df)]
        else:
            probs = [float(p) for p in preds]
        return preds, probs


class GraspMLService:
    """Service bridging SQLite/Supabase records, ml_api reference workflows, and PyBullet test runs."""

    def __init__(self, config: AppConfig, simulator: GraspSimulator | None = None) -> None:
        self.config = config
        self.simulator = simulator or GraspSimulator()

    @property
    def models_dir(self) -> Path:
        return self.config.db_path.parent / "ml_models"

    @staticmethod
    def list_algorithms() -> list[tuple[str, str]]:
        """Return [(model_id, display_name)] matching ml_api.list_models()."""
        return [(item["model_id"], item["display_name"]) for item in ml_api.list_models()]

    @staticmethod
    def list_datasets() -> list[tuple[str, str]]:
        """Return dataset source identifiers and display labels for the ML Training UI."""
        return list(DATASET_CHOICES)

    @staticmethod
    def parse_dataset_key(dataset_key: str) -> tuple[str, str | None, str | None]:
        """Parse dataset key into (mode, gripper_or_dataset_id, object_or_none)."""
        if dataset_key.startswith("ml_api:"):
            return "ml_api", dataset_key.split(":", 1)[1], None
        if dataset_key == "sqlite:all":
            return "sqlite", None, None
        parts = dataset_key.split(":")
        if len(parts) == 3 and parts[0] == "sqlite":
            return "sqlite", parts[1], parts[2]
        raise ValidationError(f"Unsupported dataset selector: {dataset_key}")

    def inspect_dataset(self, dataset_key: str, sqlite_df: pd.DataFrame | None = None) -> dict[str, Any]:
        """Inspect readiness and sample counts for either SQLite data or ml_api cohorts."""
        mode, arg1, arg2 = self.parse_dataset_key(dataset_key)
        if mode == "ml_api":
            assert arg1 is not None
            info = ml_api.get_dataset_details(arg1)
            return {
                "mode": "ml_api",
                "pairing": info["pairing"],
                "total_rows": int(info["selected_rows"]),
                "success_count": int(info["class_counts"].get("1", 0)),
                "failure_count": int(info["class_counts"].get("0", 0)),
                "ready": True,
                "message": (
                    f"Reference cohort ready: {info['selected_rows']} balanced rows "
                    f"(Success={info['class_counts'].get('1', 0)}, "
                    f"Failed={info['class_counts'].get('0', 0)}, Pairing={info['pairing']})."
                ),
            }

        df = sqlite_df if sqlite_df is not None else pd.DataFrame(columns=FEATURE_COLUMNS + ["success"])
        pos = int((df["success"] == 1).sum()) if len(df) else 0
        neg = int((df["success"] == 0).sum()) if len(df) else 0
        ready = min(pos, neg) >= GraspMLClassifier.MIN_SAMPLES_PER_CLASS
        pair_txt = f"{arg1} + {arg2}" if arg1 and arg2 else "all collected pairs"
        return {
            "mode": "sqlite",
            "pairing": pair_txt,
            "total_rows": len(df),
            "success_count": pos,
            "failure_count": neg,
            "ready": ready,
            "message": (
                f"SQLite ({pair_txt}): {len(df)} samples (Success={pos}, Failed={neg})"
                + (
                    " — Ready to train"
                    if ready
                    else f" — Need >= {GraspMLClassifier.MIN_SAMPLES_PER_CLASS} per class to train"
                )
            ),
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
        """Train classifier using teammate's ml_training CV workflow on user's SQLite data."""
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

        display_algo = ml_api.MODELS[algorithm_id]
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

    def train_from_ml_api(self, user_id: str, dataset_id: str, algorithm_id: str) -> MLModelRecord:
        """Train directly via teammate's ml_api.train_model on verified integration cohorts."""
        training = ml_api.train_model(dataset_id, algorithm_id)
        details = ml_api.get_model_details(training["model_run_id"])
        pairing = str(training["pairing"])
        if pairing == "PR2/cube_small":
            g_type, o_type = "kuka_pr2", "cube_small"
        elif pairing == "WSG-50/grasp_cylinder":
            g_type, o_type = "wsg_50", "grasp_cylinder"
        else:
            raw_g, _, raw_o = pairing.partition("/")
            g_type, o_type = raw_g.lower(), raw_o or "cube_small"

        display_algo = ml_api.MODELS[algorithm_id]
        model_uuid = new_uuid()
        metrics = {
            "source_mode": "ml_api",
            "ml_api_run_id": training["model_run_id"],
            "dataset_id": training["dataset_id"],
            "pairing": pairing,
            "candidate": training["candidate"],
            "cv_accuracy": float(training["cv_accuracy"]),
            "training_rows": int(training["training_rows"]),
            "validation_rows": int(training["validation_rows"]),
            "classifier_params": details.get("classifier_params"),
            "trained_at": details.get("trained_at") or datetime.now(timezone.utc).isoformat(),
            "test_history": [],
        }
        return MLModelRecord(
            id=model_uuid,
            user_id=user_id,
            model_name=f"{display_algo} · {training['candidate']} (Ref)",
            algorithm=algorithm_id,
            gripper_type=g_type,
            object_type=o_type,
            train_samples=int(training["training_rows"]) + int(training["validation_rows"]),
            validation_accuracy=float(training["validation_accuracy"]),
            metrics_json=metrics,
            created_at=utc_now_iso(),
        )

    def has_local_checkpoint(self, model: MLModelRecord) -> bool:
        """Return True if the serialized estimator file for this record exists on this machine."""
        meta = model.metrics_json or {}
        if meta.get("source_mode") == "ml_api":
            run_id = str(meta.get("ml_api_run_id") or "")
            return bool(run_id and (ml_api.RUNS / run_id / "selected_training_model.joblib").is_file())
        artifact_str = str(meta.get("artifact_path") or "")
        return bool(artifact_str and Path(artifact_str).is_file())

    def test_model_record(self, model: MLModelRecord, n_trials: int = 10) -> tuple[MLModelRecord, dict[str, Any]]:
        """Execute >=10 unseen PyBullet grasps, predicting before closure, and record history."""
        if not isinstance(n_trials, int) or isinstance(n_trials, bool) or n_trials < 10:
            raise ValidationError("Coursework & ML API require at least 10 unseen test grasps.")
        meta = dict(model.metrics_json or {})
        mode = meta.get("source_mode")

        if mode == "ml_api":
            run_id = str(meta.get("ml_api_run_id") or "")
            if not run_id or not (ml_api.RUNS / run_id / "selected_training_model.joblib").is_file():
                raise ValidationError(
                    "Local ml_api checkpoint not found on this machine. Please retrain first."
                )
            raw = ml_api.test_model(run_id, n_trials=int(n_trials))
            trials = [
                {
                    "trial_no": idx,
                    "attempt_id": int(t["attempt_id"]),
                    "prediction": int(t["prediction"]),
                    "probability": None,
                    "actual_success": int(t["actual_success"]),
                    "correct": bool(t["correct"]),
                }
                for idx, t in enumerate(raw["trials"], start=1)
            ]
            actual_succ = sum(t["actual_success"] for t in trials)
            phys_rate = actual_succ / len(trials) if trials else 0.0
            summary_entry = {
                "seed": raw["seed"],
                "n_trials": len(trials),
                "accuracy": float(raw["accuracy"]),
                "physical_grasp_success_rate": float(phys_rate),
                "output": str(raw["output"]),
                "tested_at": datetime.now(timezone.utc).isoformat(),
            }
        elif mode == "sqlite":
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
            eval_metrics = ml_training.evaluate(y_true, y_pred)
            phys_rate = sum(y_true) / len(y_true) if y_true else 0.0
            summary_entry = {
                "seed": seed,
                "n_trials": len(trials),
                "accuracy": float(eval_metrics["accuracy"]),
                "physical_grasp_success_rate": float(phys_rate),
                "metrics": eval_metrics,
                "output": "sqlite_kuka_unseen_test",
                "tested_at": datetime.now(timezone.utc).isoformat(),
            }
        else:
            raise ValidationError("Selected ML model has unsupported or legacy checkpoint metadata.")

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
            "output": summary_entry["output"],
            "trials": trials,
        }
