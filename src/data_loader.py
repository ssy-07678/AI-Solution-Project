import json
from pathlib import Path
from typing import Any

import pandas as pd


# Use the project root so paths work in both VS Code and Docker.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: str | Path = "config.json") -> dict[str, Any]:
# Load project settings from a JSON file and return them as a dictionary

    path = Path(config_path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    try:
        with path.open("r", encoding="utf-8") as file:
            config = json.load(file)
    except json.JSONDecodeError as error:
        raise ValueError(f"Invalid JSON configuration: {path}") from error

    if not isinstance(config, dict):
        raise ValueError("Configuration must be a JSON object.")

    return config


def load_data(config: dict[str, Any]) -> pd.DataFrame:
# Load the CSV, check the required columns and validate timestamps and labels.
# Keep missing sensor values for preprocessing later.

    data_settings = config["data"]
    path = Path(data_settings["path"])
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = pd.read_csv(path)
    features = data_settings["feature_columns"]
    target = data_settings["target_column"]
    timestamp = data_settings["timestamp_column"]
    machine_id = data_settings["machine_id_column"]

    # Check that the feature settings are valid.
    if not isinstance(features, list) or not features:
        raise ValueError("data.feature_columns must be a nonempty list.")
    if len(features) != len(set(features)):
        raise ValueError("Feature names must be unique.")
    if target in features or timestamp in features:
        raise ValueError("Target and timestamp must not be model features.")

    # Make sure all required columns exist in the CSV.
    required_columns = set(features) | {target, timestamp, machine_id}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing columns: {sorted(missing_columns)}")

    # Convert timestamps to datetime before splitting the data.
    df[timestamp] = pd.to_datetime(df[timestamp], errors="raise")
    if df[timestamp].isna().any():
        raise ValueError("Timestamp column contains missing dates.")

    # Each reading should have a valid maintenance label (0 or 1).
    if df[target].isna().any() or not df[target].isin([0, 1]).all():
        raise ValueError(f"Target '{target}' must contain only 0 and 1, with no nulls.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    return df


def split_data(
    df: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
# Train on earlier readings and test on later readings to reflect real-world use.
# A random split could let the model learn from future readings before testing on past ones.
# Keep rows with the same timestamp together to avoid overlap between the sets.
# Return X_train, X_test, y_train and y_test without imputation or scaling.

    split_settings = config["split"]
    if split_settings["method"] != "chronological":
        raise ValueError("Only 'chronological' splitting is implemented.")

    test_size = split_settings["test_size"]
    if isinstance(test_size, bool) or not isinstance(test_size, (int, float)):
        raise ValueError("split.test_size must be a number between 0 and 1.")
    if not 0 < test_size < 1:
        raise ValueError("split.test_size must be between 0 and 1.")

    timestamp = config["data"]["timestamp_column"]
    features = config["data"]["feature_columns"]
    target = config["data"]["target_column"]

    # Sort by time and find where the test set should start
    ordered = df.sort_values(timestamp, kind="mergesort").reset_index(drop=True)
    split_index = int(len(ordered) * (1 - test_size))
    if not 0 < split_index < len(ordered):
        raise ValueError("Not enough rows for the requested train/test split.")

    # Put all rows at the split timestamp in the test set to avoid overlap.
    test_start_time = ordered.loc[split_index, timestamp]
    train_rows = ordered.loc[ordered[timestamp] < test_start_time]
    test_rows = ordered.loc[ordered[timestamp] >= test_start_time]
    if train_rows.empty or test_rows.empty:
        raise ValueError("Need at least two distinct timestamps for this split.")

    # Separate input features (X) from maintenance labels (y).
    X_train = train_rows[features].copy()
    X_test = test_rows[features].copy()
    y_train = train_rows[target].copy()
    y_test = test_rows[target].copy()

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    # If run from the project root: python -m src.data_loader
    settings = load_config()
    raw_data = load_data(settings)
    X_train, X_test, y_train, y_test = split_data(raw_data, settings)

    print(f"Loaded {len(raw_data):,} rows and {len(raw_data.columns)} columns")
    print(f"Training: {len(X_train):,} rows | Testing: {len(X_test):,} rows")
    print(f"Features: {X_train.columns.tolist()}")
    print(f"Training maintenance rate: {y_train.mean():.2%}")
    print(f"Test maintenance rate: {y_test.mean():.2%}")
    print(f"Missing training temperatures (not imputed): {X_train['temperature'].isna().sum():,}")