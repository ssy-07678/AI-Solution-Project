"""Run baseline training or tuning and save individual model results.
Run from the project root use: python -m src.train --model all --stage baseline
The held-out test set is reserved for the separate evaluation script.
"""
import argparse
import json
import logging
from datetime import datetime
from pathlib import Path
from time import perf_counter
from typing import Any

import matplotlib
# Save graphs without needing a graphical display inside Docker.
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, average_precision_score,
    balanced_accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score,
)

from src.data_loader import PROJECT_ROOT, load_config, load_data, split_data
from src.models import CLASSIFIERS, ModelTrainer

LOGGER = logging.getLogger(__name__)


def configure_logging(log_file: Path) -> None:
    """Send progress messages to the terminal and a log file."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%H:%M:%S",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_file, encoding="utf-8")],
        force=True,
    )


def calculate_metrics(y_true: pd.Series, y_pred: np.ndarray,
                      y_probability: np.ndarray) -> dict[str, float]:
    """Calculate classification metrics with maintenance (1) as positive."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "average_precision": float(average_precision_score(y_true, y_probability)),
    }


def validate_model(trainer: ModelTrainer, X_train: pd.DataFrame,
                   y_train: pd.Series) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return per-fold scores and out-of-fold predictions using training data only."""
    folds, predictions = [], []
    cv = trainer.build_cv()
    for fold, (train_idx, val_idx) in enumerate(cv.split(X_train), start=1):
        start = perf_counter()
        X_fit, X_val = X_train.iloc[train_idx], X_train.iloc[val_idx]
        y_fit, y_val = y_train.iloc[train_idx], y_train.iloc[val_idx]
        if y_fit.nunique() != 2 or y_val.nunique() != 2:
            raise ValueError(f"Fold {fold} needs both target classes in train and validation.")
        LOGGER.info("Fold %d/%d | train: %s | validation: %s",
                    fold, cv.n_splits, f"{len(X_fit):,}", f"{len(X_val):,}")
        # Clone keeps hyperparameters but removes all fitted statistics.
        pipeline = clone(trainer.pipeline)
        pipeline.fit(X_fit, y_fit)
        train_scores = calculate_metrics(y_fit, pipeline.predict(X_fit),
                                         pipeline.predict_proba(X_fit)[:, 1])
        val_pred = pipeline.predict(X_val)
        val_prob = pipeline.predict_proba(X_val)[:, 1]
        val_scores = calculate_metrics(y_val, val_pred, val_prob)
        folds.append({
            "fold": fold, "train_rows": len(X_fit), "validation_rows": len(X_val),
            **{f"train_{k}": v for k, v in train_scores.items()},
            **{f"validation_{k}": v for k, v in val_scores.items()},
            "elapsed_seconds": perf_counter() - start,
        })
        predictions.append(pd.DataFrame({
            "row_index": X_val.index, "fold": fold, "actual": y_val.to_numpy(),
            "predicted": val_pred, "maintenance_probability": val_prob,
        }))
        LOGGER.info("Fold %d complete | recall: %.4f | F1: %.4f | %.2fs",
                    fold, val_scores["recall"], val_scores["f1"], folds[-1]["elapsed_seconds"])
    return pd.DataFrame(folds), pd.concat(predictions, ignore_index=True)


def save_graphs(folds: pd.DataFrame, predictions: pd.DataFrame, directory: Path,
                title: str) -> None:
    """Save a validation confusion matrix and train/validation comparison."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        predictions["actual"], predictions["predicted"], labels=[0, 1],
        display_labels=["No maintenance", "Maintenance"],
        colorbar=False, ax=ax,
    )
    ax.set_title(f"{title}\nOut-of-fold validation confusion matrix")
    fig.tight_layout()
    fig.savefig(directory / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    metrics = ["accuracy", "balanced_accuracy", "precision", "recall", "f1"]
    comparison = pd.DataFrame({
        "Training": [folds[f"train_{k}"].mean() for k in metrics],
        "Validation": [folds[f"validation_{k}"].mean() for k in metrics],
    }, index=["Accuracy", "Balanced acc.", "Precision", "Recall", "F1"])
    ax = comparison.plot.bar(figsize=(8, 4.5), rot=0)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean CV score")
    ax.set_title(f"{title}\nTraining vs validation")
    ax.legend(loc="lower right")
    ax.figure.tight_layout()
    ax.figure.savefig(directory / "train_vs_validation.png", dpi=150)
    plt.close(ax.figure)


def run_model(name: str, stage: str, config: dict[str, Any], X_train: pd.DataFrame,
              y_train: pd.Series, run_id: str) -> None:
    """Train one model, display its scores and save its experiment artifacts."""
    start = perf_counter()
    trainer = ModelTrainer(name, config)
    output = config["output"]
    directory = PROJECT_ROOT / output["results_directory"] / name / stage / run_id
    directory.mkdir(parents=True, exist_ok=False)
    model_path = PROJECT_ROOT / output["model_directory"] / name / stage / f"{run_id}.joblib"
    LOGGER.info("========== %s | %s ==========", name.upper(), stage.upper())
    LOGGER.info("Feature scaling: %s", trainer.settings["scale_features"])

    if stage == "tune":
        LOGGER.info("Starting %s search (refit metric: %s)",
                    trainer.settings["search_method"], trainer.training["primary_metric"])
        fit_start = perf_counter()
        trainer.tune(X_train, y_train)
        fit_seconds = perf_counter() - fit_start
        search = trainer.search
        pd.DataFrame(search.cv_results_).to_csv(directory / "cv_results.csv", index=False)
        LOGGER.info("Search and refit finished in %.2fs", fit_seconds)
        LOGGER.info("Best parameters: %s", search.best_params_)
        LOGGER.info("Best mean CV %s: %.4f", trainer.training["primary_metric"], search.best_score_)
        # Refit the chosen settings per fold to obtain validation predictions.
        LOGGER.info("Generating fold diagnostics for the selected settings...")
        validation_start = perf_counter()
        folds, predictions = validate_model(trainer, X_train, y_train)
        validation_seconds = perf_counter() - validation_start
    else:
        validation_start = perf_counter()
        folds, predictions = validate_model(trainer, X_train, y_train)
        validation_seconds = perf_counter() - validation_start
        LOGGER.info("Fitting baseline on all training records...")
        fit_start = perf_counter()
        trainer.train(X_train, y_train)
        fit_seconds = perf_counter() - fit_start
        LOGGER.info("Full training fit completed in %.2fs", fit_seconds)

    keys = config["training"]["scoring_metrics"]
    train_mean = {k: float(folds[f"train_{k}"].mean()) for k in keys}
    val_mean = {k: float(folds[f"validation_{k}"].mean()) for k in keys}
    val_std = {k: float(folds[f"validation_{k}"].std(ddof=0)) for k in keys}
    pooled = calculate_metrics(predictions["actual"], predictions["predicted"].to_numpy(),
                               predictions["maintenance_probability"].to_numpy())
    matrix = confusion_matrix(predictions["actual"], predictions["predicted"], labels=[0, 1])
    LOGGER.info("Mean cross-validation scores:\n%s", pd.DataFrame({
        "Training": train_mean, "Validation": val_mean, "Val SD": val_std,
    }).to_string(float_format=lambda v: f"{v:.4f}"))
    LOGGER.info("Pooled validation scores (%s rows):\n%s", f"{len(predictions):,}",
                pd.Series(pooled).to_string(float_format=lambda v: f"{v:.4f}"))
    LOGGER.info("Validation confusion matrix (rows=actual, cols=predicted; labels 0,1):\n%s", matrix)
    if stage == "tune":
        LOGGER.info("Tuned validation scores use the parameter-selection folds; not final test scores.")

    trainer.save(model_path)
    folds.to_csv(directory / "fold_metrics.csv", index=False)
    predictions.to_csv(directory / "validation_predictions.csv", index=False)
    save_graphs(folds, predictions, directory, f"{name.replace('_', ' ').title()} - {stage}")
    summary = {
        "model": name, "stage": stage, "run_id": run_id,
        "evaluation_split": "time_series_cross_validation_training_only",
        "cv_splits": trainer.training["cv_splits"],
        "primary_metric": trainer.training["primary_metric"],
        "training_rows": len(X_train), "validation_rows": len(predictions),
        "feature_columns": list(X_train.columns),
        "scale_features": trainer.settings["scale_features"],
        "training_mean": train_mean, "validation_mean": val_mean, "validation_std": val_std,
        "pooled_validation_metrics": pooled, "confusion_matrix": matrix.tolist(),
        "classifier_params": trainer.pipeline.named_steps["classifier"].get_params(),
        "best_search_params": trainer.search.best_params_ if trainer.search is not None else None,
        "fit_seconds": fit_seconds, "validation_seconds": validation_seconds,
        "total_seconds": perf_counter() - start,
        "model_path": str(model_path.relative_to(PROJECT_ROOT)) if model_path.is_relative_to(PROJECT_ROOT) else str(model_path),
    }
    (directory / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (directory / "config_snapshot.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    LOGGER.info("Saved pipeline: %s", model_path)
    LOGGER.info("Saved metrics and graphs: %s", directory)
    LOGGER.info("Model completed in %.2fs", perf_counter() - start)


def main() -> None:
    """Load data once and run the requested models and training stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["all", *CLASSIFIERS], default="all")
    parser.add_argument("--stage", choices=["baseline", "tune"], default="baseline")
    parser.add_argument("--config", default="config.json", help="Path to project configuration")
    parser.add_argument("--run-id", help="Optional unique run ID for coordinating training and evaluation")
    args = parser.parse_args()
    if args.run_id and (not args.run_id.replace("_", "").replace("-", "").isalnum()):
        parser.error("--run-id must contain only letters, numbers, underscores or hyphens.")
    config = load_config(args.config)
    configure_logging(PROJECT_ROOT / config["output"]["log_file"])
    run_id = args.run_id or datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    LOGGER.info("Run: %s | stage: %s", run_id, args.stage)
    start = perf_counter()
    raw = load_data(config)
    X_train, X_test, y_train, _ = split_data(raw, config)
    timestamp = config["data"]["timestamp_column"]
    if raw[timestamp].duplicated().any():
        raise ValueError("Repeated timestamps require grouped time-series CV to keep equal timestamps in one fold.")
    LOGGER.info("Loaded %s rows | training: %s | reserved test: %s",
                f"{len(raw):,}", f"{len(X_train):,}", f"{len(X_test):,}")
    LOGGER.info("Training maintenance rate: %.2f%% | features: %d", y_train.mean() * 100, X_train.shape[1])
    names = list(CLASSIFIERS) if args.model == "all" else [args.model]
    for name in names:
        run_model(name, args.stage, config, X_train, y_train, run_id)
    LOGGER.info("All requested models completed in %.2fs. Test set not evaluated.", perf_counter() - start)


if __name__ == "__main__":
    main()