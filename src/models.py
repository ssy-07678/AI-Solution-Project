# Build, train and tune the maintenance classification models.
from copy import deepcopy
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.preprocessing import build_preprocessor

CLASSIFIERS = {
    "logistic_regression": LogisticRegression,
    "decision_tree": DecisionTreeClassifier,
    "random_forest": RandomForestClassifier,
}


def build_scoring(metrics: list[str]) -> dict[str, Any]:
    """Return CV scorers, handling cases with no positive predictions."""
    binary = {
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
    }
    return {name: binary.get(name, name) for name in metrics}


class ModelTrainer:
    """Train a selected classifier with the shared preprocessing pipeline."""

    def __init__(self, name: str, config: dict[str, Any]) -> None:
        """Store model settings and create an unfitted pipeline."""
        if name not in CLASSIFIERS or name not in config["models"]:
            raise ValueError(f"Unsupported model: {name}")
        self.name = name
        self.config = deepcopy(config)
        self.settings = self.config["models"][name]
        self.training = self.config["training"]
        self.pipeline = self.build_pipeline()
        self.search: GridSearchCV | RandomizedSearchCV | None = None

    def build_model(self) -> BaseEstimator:
        """Create the classifier using its baseline parameters."""
        params = dict(self.settings["baseline_params"])
        params.setdefault("random_state", self.training["random_state"])
        # Parallelise the search rather than each forest inside the search.
        if self.name == "random_forest":
            params.setdefault("n_jobs", 1)
        return CLASSIFIERS[self.name](**params)

    def build_pipeline(self) -> Pipeline:
        """Combine unfitted preprocessing with the selected classifier."""
        config = deepcopy(self.config)
        config["preprocessing"]["scale_features"] = self.settings["scale_features"]
        return Pipeline([
            ("preprocessor", build_preprocessor(config)),
            ("classifier", self.build_model()),
        ])

    def build_cv(self) -> TimeSeriesSplit:
        """Create expanding-window CV using earlier readings for training."""
        if self.training["cv_method"] != "time_series":
            raise ValueError("Only time_series cross-validation is supported.")
        return TimeSeriesSplit(n_splits=self.training["cv_splits"])

    def train(self, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
        """Fit the baseline pipeline on all training records."""
        self.pipeline = self.build_pipeline()
        self.search = None
        self.pipeline.fit(X_train, y_train)
        return self.pipeline

    def tune(self, X_train: pd.DataFrame, y_train: pd.Series) -> Pipeline:
        """Search the configured parameters and refit the best pipeline."""
        scoring = build_scoring(self.training["scoring_metrics"])
        primary = self.training["primary_metric"]
        if primary not in scoring:
            raise ValueError("primary_metric must be included in scoring_metrics.")
        common = {
            "estimator": self.build_pipeline(),
            "cv": self.build_cv(),
            "scoring": scoring,
            "refit": primary,
            "n_jobs": self.training["n_jobs"],
            "verbose": self.training["verbose"],
            "return_train_score": self.training["return_train_score"],
            "error_score": "raise",
        }
        # The prefix tells sklearn to tune the classifier inside the pipeline.
        method = self.settings["search_method"]
        if method == "grid":
            grid = {f"classifier__{key}": values
                    for key, values in self.settings["param_grid"].items()}
            self.search = GridSearchCV(param_grid=grid, **common)
        elif method == "random":
            distributions = {f"classifier__{key}": values
                             for key, values in self.settings["param_distributions"].items()}
            self.search = RandomizedSearchCV(
                param_distributions=distributions,
                n_iter=self.settings["n_iter"],
                random_state=self.training["random_state"],
                **common,
            )
        else:
            raise ValueError(f"Unsupported search method: {method}")
        self.search.fit(X_train, y_train)
        self.pipeline = self.search.best_estimator_
        return self.pipeline

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict maintenance labels using the fitted pipeline."""
        return self.pipeline.predict(X)

    def save(self, path: Path) -> None:
        """Save the fitted preprocessing and classifier together."""
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.pipeline, path, compress=3)