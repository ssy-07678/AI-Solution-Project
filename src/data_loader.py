"""Load raw machine readings through SQLite and split them for model training.
"""

import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pandas as pd


# Paths are resolved relative to the project, not the current terminal folder.
# This works both in a local VS Code environment and in the Docker container.
PROJECT_ROOT = Path(__file__).resolve().parent.parent


def load_config(config_path: str | Path = "config.json") -> dict[str, Any]:
    """Read project settings from a JSON file in the project root.

    Args:
        config_path: Relative-to-project path or absolute path to the JSON file.

    Returns:
        Parsed settings as a dictionary.

    Raises:
        FileNotFoundError: The configuration file does not exist.
        ValueError: The file is not valid JSON or is not a JSON object.
    """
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


def read_from_sqlite(csv_path: Path, sqlite_settings: dict[str, Any]) -> pd.DataFrame:
    """Import the CSV into SQLite and retrieve the readings with a SQL query.

    Args:
        csv_path: Path to the original dataset.
        sqlite_settings: Database path and table name from config.json.

    Returns:
        DataFrame containing all raw readings from the SQLite table.

    Raises:
        ValueError: The table name or database path is invalid.
        RuntimeError: SQLite cannot import or retrieve the readings.
    """
    table = sqlite_settings["table_name"]
    if not isinstance(table, str) or not table.isidentifier():
        raise ValueError("SQLite table name must be a valid identifier.")

    database_path = sqlite_settings["database_path"]
    if not isinstance(database_path, str) or not database_path.strip():
        raise ValueError("SQLite database path must be a nonempty string.")

    # Use an in-memory database by default. A file path can also be configured.
    if database_path != ":memory:":
        path = Path(database_path)
        if not path.is_absolute():
            path = PROJECT_ROOT / path
        path.parent.mkdir(parents=True, exist_ok=True)
        database_path = str(path)

    raw_data = pd.read_csv(csv_path)

    try:
        # Reimport each time so the table always matches the current CSV.
        # closing() ensures the connection is closed even if an error occurs.
        with closing(sqlite3.connect(database_path)) as connection:
            raw_data.to_sql(table, connection, if_exists="replace", index=False)
            return pd.read_sql_query(f'SELECT * FROM "{table}"', connection)
    except (sqlite3.Error, pd.errors.DatabaseError) as error:
        raise RuntimeError(f"Unable to import or retrieve readings from SQLite: {error}") from error


def load_data(config: dict[str, Any]) -> pd.DataFrame:
    """Load raw readings through SQLite and validate them without preprocessing.

    Args:
        config: Project settings returned by load_config().

    Returns:
        Raw DataFrame with a parsed datetime column; sensor NaNs are kept.

    Raises:
        FileNotFoundError: The CSV cannot be found.
        RuntimeError: SQLite ingestion fails.
        ValueError: Required columns or valid timestamps/labels are missing.
    """
    data_settings = config["data"]
    path = Path(data_settings["path"])
    if not path.is_absolute():
        path = PROJECT_ROOT / path

    if not path.is_file():
        raise FileNotFoundError(f"Dataset not found: {path}")

    df = read_from_sqlite(path, data_settings["sqlite"])
    features = data_settings["feature_columns"]
    target = data_settings["target_column"]
    timestamp = data_settings["timestamp_column"]
    machine_id = data_settings["machine_id_column"]

    if not isinstance(features, list) or not features:
        raise ValueError("data.feature_columns must be a nonempty list.")
    if len(features) != len(set(features)):
        raise ValueError("Feature names must be unique.")
    if target in features or timestamp in features or machine_id in features:
        raise ValueError("Target, timestamp and machine ID must not be model features.")

    required_columns = set(features) | {target, timestamp, machine_id}
    missing_columns = required_columns - set(df.columns)
    if missing_columns:
        raise ValueError(f"Dataset is missing columns: {sorted(missing_columns)}")

    # Parsing timestamps is safe before splitting as it does not learn from data.
    df[timestamp] = pd.to_datetime(df[timestamp], errors="raise")
    if df[timestamp].isna().any():
        raise ValueError("Timestamp column contains missing dates.")

    # Labels must be known for supervised model training and evaluation.
    if df[target].isna().any() or not df[target].isin([0, 1]).all():
        raise ValueError(f"Target '{target}' must contain only 0 and 1, with no nulls.")

    if df.empty:
        raise ValueError("Dataset is empty.")

    return df


def split_data(
    df: pd.DataFrame, config: dict[str, Any]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Split earlier readings for training and later readings for final testing.

    Rows sharing a timestamp are kept in the same set.

    Args:
        df: Raw data returned by load_data().
        config: Project settings returned by load_config().

    Returns:
        X_train, X_test, y_train, y_test (in this order).

    Raises:
        ValueError: Split settings or available timestamps are unsuitable.
    """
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

    ordered = df.sort_values(timestamp, kind="mergesort").reset_index(drop=True)
    split_index = int(len(ordered) * (1 - test_size))
    if not 0 < split_index < len(ordered):
        raise ValueError("Not enough rows for the requested train/test split.")

    # All rows at the boundary timestamp go to the test set, avoiding
    # the same timestamp appearing in both training and testing.
    test_start_time = ordered.loc[split_index, timestamp]
    train_rows = ordered.loc[ordered[timestamp] < test_start_time]
    test_rows = ordered.loc[ordered[timestamp] >= test_start_time]
    if train_rows.empty or test_rows.empty:
        raise ValueError("Need at least two distinct timestamps for this split.")

    X_train = train_rows[features].copy()
    X_test = test_rows[features].copy()
    y_train = train_rows[target].copy()
    y_test = test_rows[target].copy()

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    # Quick check: python -m src.data_loader (run from the project root).
    settings = load_config()
    raw_data = load_data(settings)
    X_train, X_test, y_train, y_test = split_data(raw_data, settings)

    print(f"Loaded {len(raw_data):,} rows and {len(raw_data.columns)} columns from SQLite")
    print(f"Training: {len(X_train):,} rows | Testing: {len(X_test):,} rows")
    print(f"Features: {X_train.columns.tolist()}")
    print(f"Training maintenance rate: {y_train.mean():.2%}")
    print(f"Test maintenance rate: {y_test.mean():.2%}")
    
    # Show the time boundary and confirm that preprocessing has not been applied.
    timestamp = settings["data"]["timestamp_column"]
    ordered = raw_data.sort_values(timestamp, kind="mergesort").reset_index(drop=True)
    print(f"Training period: {ordered.loc[X_train.index, timestamp].min()} to "
          f"{ordered.loc[X_train.index, timestamp].max()}")
    print(f"Testing period: {ordered.loc[X_test.index, timestamp].min()} to "
          f"{ordered.loc[X_test.index, timestamp].max()}")
    print("Missing values in training features (not imputed):")
    print(X_train.isna().sum().to_string())