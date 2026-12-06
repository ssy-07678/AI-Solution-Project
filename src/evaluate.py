# Evaluate the saved models on the held-out test rows and rank the features.
import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.pipeline import Pipeline

from src.data_loader import PROJECT_ROOT, load_config, load_data, split_data
from src.models import CLASSIFIERS
from src.train import calculate_metrics, configure_logging

LOGGER = logging.getLogger(__name__)
TOP_FEATURES = 15   # number of features shown in the importance chart


def find_model(config: dict[str, Any], model_name: str, stage: str, run_id: str | None = None) -> Path:
    # Return the saved model file for the chosen model and stage: the one matching run_id,
    # or the newest if no run_id is given. Raises FileNotFoundError if it does not exist.
    folder = PROJECT_ROOT / config['output']['model_directory'] / model_name / stage
    if run_id:
        files = [folder / f'{run_id}.joblib']
    else:
        files = sorted(folder.glob('*.joblib'))[-1:]
    if not files or not files[0].exists():
        raise FileNotFoundError(f'No saved model found in {folder}. Run src.train first.')
    return files[0]


def get_importance(model: Pipeline) -> pd.DataFrame:
    # Return the features ranked by importance, named as they are after preprocessing.
    # Trees and forests give feature_importances_, logistic regression gives its coefficients.
    # Raises ValueError for any other classifier.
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
    # Save the test confusion matrix and the chart of the most important features.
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
    # Return the scores as text with four decimal places.
    return scores.to_string(float_format=lambda value: f'{value:.4f}')


def evaluate_model(name: str, stage: str, config: dict[str, Any], X_test: pd.DataFrame,
                   y_test: pd.Series, run_id: str | None = None) -> dict[str, float]:
    # Load one saved model, score it on the test rows and save the scores, graphs and ranking.
    model_path = find_model(config, name, stage, run_id)
    model = joblib.load(model_path)
    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]
    metrics = calculate_metrics(y_test, predictions, probabilities)
    matrix = confusion_matrix(y_test, predictions, labels=[0, 1])
    importance = get_importance(model)

    # Test results are saved next to the validation results of the same training run.
    output = config['output']
    directory = PROJECT_ROOT / output['results_directory'] / name / stage / model_path.stem / 'test'
    directory.mkdir(parents=True, exist_ok=True)
    importance.to_csv(directory / 'feature_importance.csv', index=False)
    title = f'{name} - {stage}'.replace('_', ' ').title()
    save_graphs(y_test, predictions, importance, directory, title)
    summary = {
        'model': name, 'stage': stage, 'model_file': model_path.name,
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
    # Load the test rows once, then evaluate the requested models.
    parser = argparse.ArgumentParser(description='Evaluate saved models on the held-out test set.')
    parser.add_argument('--model', choices=['all', *CLASSIFIERS], default='all')
    parser.add_argument('--stage', choices=['baseline', 'tune'], default='baseline')
    parser.add_argument('--run-id', default=None,
                        help='Saved run to evaluate (one model only). The newest run is used if left out.')
    parser.add_argument('--config', default='config.json', help='Path to project configuration')
    args = parser.parse_args()
    if args.run_id and args.model == 'all':
        parser.error('--run-id needs a single --model.')

    config = load_config(args.config)
    configure_logging(PROJECT_ROOT / config['output']['log_file'])
    _, X_test, _, y_test = split_data(load_data(config), config)
    LOGGER.info('Test rows: %s | stage: %s', f'{len(X_test):,}', args.stage)
    names = list(CLASSIFIERS) if args.model == 'all' else [args.model]
    results = {name: evaluate_model(name, args.stage, config, X_test, y_test, args.run_id)
               for name in names}
    # One table with all the models side by side.
    LOGGER.info('Test scores for all models (%s stage):\n%s', args.stage,
                format_scores(pd.DataFrame(results).T))


if __name__ == '__main__':
    main()
