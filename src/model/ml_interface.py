"""Abstract ML interface & DataFrame adapter reserved for teammate ML integration."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass
class MLTrainingResult:
    """Standard summary returned when an ML classifier is trained."""

    model_name: str
    algorithm: str
    train_samples: int
    validation_accuracy: float
    metrics: dict[str, Any]


class BaseGraspClassifier(ABC):
    """Contract for scikit-learn grasp classifiers to be merged later."""

    @abstractmethod
    def train(self, dataset: pd.DataFrame, **hyperparameters: Any) -> MLTrainingResult:
        """Train classifier on a balanced DataFrame (6D pose features + binary success)."""

    @abstractmethod
    def predict(self, poses: pd.DataFrame) -> list[int]:
        """Predict binary grasp success labels for candidate 6D pose rows."""
