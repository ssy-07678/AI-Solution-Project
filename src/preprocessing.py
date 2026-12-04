# Preprocessing for the machine maintenance pipeline.
from typing import Any

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.data_loader import load_config

# Used for any setting missing from the 'preprocessing' block in config.json
DEFAULT_SETTINGS = {
    'imputation_strategy': 'median',
    'scale_features': True,
    'vibration_column': 'vibration',
    'categorical_columns': ['failure_type', 'machine_status'],   # one-hot encoded when they are features
}
VALID_STRATEGIES = ('mean', 'median', 'most_frequent')


def get_settings(config: dict[str, Any]) -> dict[str, Any]:
    # Take the config dictionary from load_config() and return the preprocessing settings,
    # using the defaults for anything the config does not set.
    settings = dict(DEFAULT_SETTINGS)
    settings.update(config.get('preprocessing', {}))
    return settings


class MachinePreprocessor:
    # Builds the preprocessing steps for the model input columns.
    # The steps are returned unfitted, so the model pipeline fits them on the training rows only
    # and reuses the learned values on the test rows.

    def __init__(self, settings: dict[str, Any], feature_columns: list[str]):
        # Store the settings and the input column names. Raises ValueError if the
        # imputation strategy is not supported or no feature columns are given.
        if settings['imputation_strategy'] not in VALID_STRATEGIES:
            raise ValueError(
                f'imputation_strategy must be one of {VALID_STRATEGIES}, got {settings["imputation_strategy"]!r}.'
            )
        if not feature_columns:
            raise ValueError('feature_columns must be a nonempty list.')
        self.settings = settings
        self.feature_columns = feature_columns

    def fix_vibration(self, X: pd.DataFrame) -> pd.DataFrame:
        # Return a copy of the input DataFrame with negative vibration readings made positive
        # (sign error found in the EDA). Raises TypeError if the input is not a DataFrame.
        if not isinstance(X, pd.DataFrame):
            raise TypeError(f'X must be a pandas DataFrame, got {type(X).__name__}.')
        X = X.copy()                                  # keep the original data unchanged
        column = self.settings['vibration_column']
        if column in X.columns:                       # skip if vibration is not one of the features
            X[column] = X[column].abs()               # abs() removes the minus sign
        return X

    def build(self) -> Pipeline:
        # Return the unfitted preprocessing Pipeline: fix vibration, fill blanks,
        # scale the numbers and one-hot encode the category columns.

        # Text or code columns, only if they are among the chosen features
        categorical = [c for c in self.settings['categorical_columns'] if c in self.feature_columns]
        numeric = [c for c in self.feature_columns if c not in categorical]

        # Numbers: fill blanks with the training median, then scale
        number_steps = [('imputer', SimpleImputer(strategy=self.settings['imputation_strategy']))]
        if self.settings['scale_features']:
            number_steps.append(('scaler', StandardScaler()))

        columns = ColumnTransformer([
            ('numbers', Pipeline(number_steps), numeric),
            ('categories', OneHotEncoder(handle_unknown='ignore', sparse_output=False), categorical),
        ])
        return Pipeline([
            ('fix_vibration', FunctionTransformer(self.fix_vibration, feature_names_out='one-to-one')),
            ('columns', columns),
        ])


def build_preprocessor(config: dict[str, Any] | None = None) -> Pipeline:
    # Return the unfitted preprocessing Pipeline. This is the function the model code calls.
    # It takes the config dictionary from load_config() (or loads config.json if None)
    # and raises KeyError if data.feature_columns is missing.
    if config is None:
        config = load_config()
    try:
        feature_columns = config['data']['feature_columns']
    except KeyError as error:
        raise KeyError(f'config.json is missing the setting {error}.') from error
    return MachinePreprocessor(get_settings(config), feature_columns).build()