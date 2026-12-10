"""Evaluate saved pipelines on the held-out test rows and rank the features."""
import argparse
import json
import logging
import warnings
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.pipeline import Pipeline

from src.data_loader import PROJECT_ROOT, load_config, load_data, split_data
from src.models import CLASSIFIERS
from src.train import calculate_metrics, configure_logging

LOGGER = logging.getLogger(__name__)
TOP_FEATURES = 15   # number of features shown in the importance chart


def find_model(config: dict[str, Any], model_name: str, stage: str, run_id: str | None = None) -> Path:
    """Find the specified saved run, or the newest run for the model and stage."""
    folder = PROJECT_ROOT / config['output']['model_directory'] / model_name / stage
    if run_id:
        files = [folder / f'{run_id}.joblib']
    else:
        files = sorted(folder.glob('*.joblib'))[-1:]
    if not files or not files[0].exists():
        raise FileNotFoundError(f'No saved model found in {folder}. Run src.train first.')
    return files[0]


def get_importance(model: Pipeline) -> pd.DataFrame:
    """Rank transformed features using tree importance or absolute coefficients."""
    classifier = model.named_steps['classifier']
    if hasattr(classifier, 'feature_importances_'):
        values = classifier.feature_importances_
    elif hasattr(classifier, 'coef_'):
        values = np.abs(classifier.coef_[0])          # size of the coefficient, ignoring the sign
    else:
        raise ValueError(f'{type(classifier).__name__} has no feature importance.')
    names = model.named_steps['preprocessor'].get_feature_names_out()
    table = pd.DataFrame({'feature': names, 'importance': values})
    return table.sort_values('importance', ascending=False).reset_index(drop=True)


def save_graphs(y_test: pd.Series, predictions: np.ndarray, importance: pd.DataFrame,
                directory: Path, title: str) -> None:
    """Save the test confusion matrix and feature importance chart."""
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_test, predictions, labels=[0, 1],
        display_labels=['No maintenance', 'Maintenance'], colorbar=False, ax=ax,
    )
    ax.set_title(f'{title}\nTest confusion matrix')
    fig.tight_layout()
    fig.savefig(directory / 'test_confusion_matrix.png', dpi=150)
    plt.close(fig)

    top = importance.head(TOP_FEATURES).iloc[::-1]    # reversed so the biggest bar is at the top
    ax = top.plot.barh(x='feature', y='importance', figsize=(8, 5), legend=False)
    ax.set_title(f'{title}\nTop {len(top)} features')
    ax.set_xlabel('Importance')
    ax.figure.tight_layout()
    ax.figure.savefig(directory / 'feature_importance.png', dpi=150)
    plt.close(ax.figure)


def format_scores(scores: pd.Series | pd.DataFrame) -> str:
    """Format scores to four decimal places for logging."""
    return scores.to_string(float_format=lambda value: f'{value:.4f}')


def evaluate_model(name: str, stage: str, config: dict[str, Any], X_test: pd.DataFrame,
                   y_test: pd.Series, run_id: str | None = None) -> dict[str, float]:
    """Load one saved pipeline and save its held-out metrics and diagnostics."""
    model_path = find_model(config, name, stage, run_id)
    output = config['output']
    run_directory = PROJECT_ROOT / output['results_directory'] / name / stage / model_path.stem
    snapshot_path = run_directory / 'config_snapshot.json'
    # A matching training configuration prevents evaluating with a different split or feature set.
    training_config = load_config(snapshot_path)
    for section in ('data', 'split'):
        if training_config[section] != config[section]:
            raise ValueError(f'{section} settings differ from {snapshot_path}. Use the training configuration.')
    # Saved sklearn models should be loaded with the same sklearn version used for training.
    with warnings.catch_warnings():
        warnings.simplefilter('error', InconsistentVersionWarning)
        try:
            model = joblib.load(model_path)
        except InconsistentVersionWarning as error:
            raise RuntimeError(f'Incompatible scikit-learn version for {model_path.name}. '
                               'Use the training environment or retrain the model.') from error
    if list(model.feature_names_in_) != list(X_test.columns):
        raise ValueError(f'Feature columns do not match the saved model: {model_path}')
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    metrics = calculate_metrics(y_test, predictions, probabilities)
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    importance = get_importance(model)

    # Test results are saved next to the validation results of the same training run.
    directory = run_directory / 'test'
    directory.mkdir(parents=True, exist_ok=True)
    importance.to_csv(directory / 'feature_importance.csv', index=False)
    pd.DataFrame({'row_index': X_test.index, 'actual': y_test.to_numpy(),
                  'predicted': predictions, 'maintenance_probability': probabilities}).to_csv(
                      directory / 'test_predictions.csv', index=False)
    title = f'{name} - {stage}'.replace('_', ' ').title()
    save_graphs(y_test, predictions, importance, directory, title)
    summary = {
        'model': name, 'stage': stage, 'model_file': model_path.name,
        'importance_method': ('impurity-based importance' if hasattr(model.named_steps['classifier'], 'feature_importances_')
                              else 'absolute coefficient magnitude'),
        'test_rows': len(y_test), 'test_metrics': metrics,
        'confusion_matrix': matrix.tolist(),
        'top_features': importance.head(TOP_FEATURES).to_dict('records'),
    }
    (directory / 'test_metrics.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')

    # One message per model, ending with a blank line, so the blocks are easy to tell apart.
    LOGGER.info(
        '%s | %s | TEST (model file: %s)\n'
        'Test scores:\n%s\n'
        'Confusion matrix (rows=actual, cols=predicted; labels 0,1):\n%s\n'
        'Top 5 features:\n%s\n'
        'Saved to: %s\n',
        name.upper(), stage.upper(), model_path.name, format_scores(pd.Series(metrics)),
        matrix, importance.head(5).to_string(index=False), directory,
    )
    return metrics


def main() -> None:
    """Load the test rows once and evaluate the requested saved models."""
    parser = argparse.ArgumentParser(description='Evaluate saved models on the held-out test set.')
    parser.add_argument('--model', choices=['all', *CLASSIFIERS], default='all')
    parser.add_argument('--stage', choices=['baseline', 'tune'], default='tune')
    parser.add_argument('--run-id', default=None,
                        help='Saved run ID (shared by all requested models if --model all). Defaults to newest per model.')
    parser.add_argument('--config', default='config.json', help='Path to project configuration')
    args = parser.parse_args()
    if args.run_id and not args.run_id.replace('_', '').replace('-', '').isalnum():
        parser.error('--run-id must contain only letters, numbers, underscores or hyphens.')

    config = load_config(args.config)
    configure_logging(PROJECT_ROOT / config['output']['log_file'])
    _, X_test, _, y_test = split_data(load_data(config), config)
    LOGGER.info('Test rows: %s | stage: %s', f'{len(X_test):,}', args.stage)
    names = list(CLASSIFIERS) if args.model == 'all' else [args.model]
    # Resolve the model versions once so the comparison identifies the exact evaluated files.
    run_ids = {name: find_model(config, name, args.stage, args.run_id).stem for name in names}
    results = {name: evaluate_model(name, args.stage, config, X_test, y_test, run_ids[name])
               for name in names}
    comparison = pd.DataFrame(results).T
    comparison.index.name = 'model'
    comparison.insert(0, 'run_id', [run_ids[name] for name in comparison.index])
    output = PROJECT_ROOT / config['output']['results_directory']
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    comparison_path = output / f'test_comparison_{args.stage}_{stamp}.csv'
    comparison.to_csv(comparison_path)
    LOGGER.info('Test scores (%s stage):\n%s', args.stage, format_scores(comparison))
    LOGGER.info('Comparison saved to: %s', comparison_path)


if __name__ == '__main__':
    main()
