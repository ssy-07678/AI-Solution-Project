# Machine Maintenance Prediction: EGT309 AI Solution Project

## Group information

- Group name: Beans
- Group members: Shu Ying & Mugdha
- GitHub repository: https://github.com/ssy-07678/AI-Solution-Project

### Contributions

| File | Contributor(s) |
| --- | --- |
| `src/data_loader.py` | Shu Ying |
| `src/preprocessing.py` | Mugdha |
| `src/models.py` | Shu Ying |
| `src/train.py` | Shu Ying |
| `src/evaluate.py` | Mugdha |


## Objective

Predict whether a machine requires maintenance (`maintenance_required`: 0 = no, 1 = yes) using historical machine-condition readings. The task is binary classification. The supplied dataset contains 100,000 records from 50 machines.

## Project Structure Overview

```text
AI-Solution-Project/
├── .devcontainer/          # Docker development environment
├── data/                   # Original machine readings dataset
├── src/
│   ├── data_loader.py      # Data ingestion and splitting
│   ├── preprocessing.py    # Data cleaning, encoding and scaling
│   ├── models.py           # Reusable model training and tuning class
│   ├── train.py            # Training and validation workflow
│   └── evaluate.py         # Model evaluation and feature importance
├── saved_model/            # Saved model pipelines
├── outputs/                # Experiment results, metrics and graphs
├── eda.ipynb               # Exploratory data analysis
├── config.json             # Main pipeline configuration
├── config_sensor_only.json # Sensor-only experiment configuration
├── Dockerfile              # Container environment
├── requirements.txt        # Python dependencies
├── run.sh                  # End-to-end pipeline execution
└── README.md               # Project documentation
```

## How to run

Use Python 3.11, as used by the original notebook and Docker environment. Run commands from the project root. `run.sh` requires Bash (Linux, macOS, WSL, Git Bash or the Docker terminal).

### Local environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
bash run.sh
```

On Windows PowerShell, activate with `.\.venv\Scripts\Activate.ps1` instead and use the individual Python module commands below. For a Windows-created virtual environment in Git Bash, use `source .venv/Scripts/activate`.

The supplied saved models were trained with scikit-learn 1.9.1, which is pinned in `requirements.txt` for Joblib compatibility. The other required packages are listed without exact version pins. Use the original training environment to evaluate existing saved models. If the pinned version cannot be installed, do not load the old models with a different version; use the original environment or retrain with a consistently installed version.

### Docker development environment (VS Code)

1. Start Docker Desktop and install VS Code's Dev Containers extension.
2. Open this project folder in VS Code.
3. Use **Dev Containers: Reopen in Container** (Command Palette).
4. In the container terminal, run `python -m src.data_loader`, open `eda.ipynb` with the Python 3 kernel, or execute `bash run.sh`.

The dev container builds from the same Dockerfile used to execute the pipeline. Its `overrideCommand` setting keeps the container available for interactive development. The notebook is available through VS Code's Jupyter extension.

### Run the pipeline inside Docker

From the project root in Bash/WSL:

```bash
docker build -t machine-maintenance .
docker run --rm --mount "type=bind,source=$(pwd),target=/workspace" machine-maintenance
```

The default container command runs `bash run.sh`. The bind mount keeps generated files on the host after the container exits. In PowerShell, use:

```powershell
docker build -t machine-maintenance .
docker run --rm --mount "type=bind,source=$($PWD.Path),target=/workspace" machine-maintenance
```

For a shorter run or a different configuration, override the container command, e.g. in Bash:

```bash
docker run --rm --mount "type=bind,source=$(pwd),target=/workspace" machine-maintenance bash run.sh config.json decision_tree tune
```

To evaluate existing models without retraining:

```bash
docker run --rm --mount "type=bind,source=$(pwd),target=/workspace" machine-maintenance python -m src.evaluate --model all --stage tune
```

### Run options

```bash
# Default: baseline + tuning + held-out evaluation of tuned models
bash run.sh
# Train and evaluate one model
bash run.sh config.json decision_tree tune
# Train and evaluate sensor-only baseline models (separate output folders)
bash run.sh config_sensor_only.json all baseline
# See command options
bash run.sh --help
```

The same run ID is passed to training and evaluation so the script evaluates the exact models it just generated, instead of selecting an earlier saved model. For `all` stage, baseline and tuned artifacts are saved, but only tuned candidates are evaluated on the held-out data. For `baseline` or `tune`, the chosen stage is trained and evaluated. `run.sh` stops on errors. Repeated runs generate new timestamped folders.

For individual stages and experiments:

```bash
python -m src.train --model all --stage baseline
python -m src.train --model all --stage tune
python -m src.evaluate --model all --stage tune
python -m src.train --config config_sensor_only.json --model all --stage baseline
```

The project has two main configurations: `config.json` for the nine-feature pipeline and `config_sensor_only.json` for the five-feature comparison. Settings such as feature columns, test size, CV folds, model hyperparameters, search method and output locations can be changed without rewriting the Python scripts.

The current `config.json` runs the full Logistic Regression and Decision Tree grids, but uses a one-candidate Random Forest search to reproduce the selected five-tree configuration. The original 20-candidate Random Forest search is documented in `outputs/random_forest/tune/20261205_123655_241920/`, including its `config_snapshot.json` and `cv_results.csv`. To repeat that search, copy its configuration snapshot to a new JSON file, optionally change the output locations to separate the new experiment, and pass it to `src.train` using `--config`. Do not use the held-out test results to adjust model hyperparameters.

When evaluating existing models, the evaluator chooses the last saved filename in alphabetical order per model unless `--run-id` is supplied. This corresponds to the latest run for the usual timestamp-based filenames, but custom IDs may sort differently. Use an explicit ID to evaluate a specific historical experiment. With `--model all`, a supplied ID must exist for every model. The selected tuned candidate IDs used for the reported results are:

| Model | Run ID |
| --- | --- |
| Logistic Regression | `20261205_122233_663016` |
| Decision Tree | `20261205_122839_590077` |
| Random Forest | `20261205_125656_500867` |

For example:

```bash
python -m src.evaluate --model logistic_regression --stage tune --run-id 20261205_122233_663016
```

Keep each saved model with its training `config_snapshot.json` in `outputs/`. Re-evaluating the same run updates its existing `test/` directory. Evaluation checks that data/split settings and feature names match the original run and rejects incompatible scikit-learn versions. Keep the original CSV unchanged when evaluating historical models; settings checks alone cannot prove that the CSV content is identical.

## EDA and preprocessing findings

- The dataset has 100,000 rows, 13 columns and 50 machine IDs. The target is imbalanced: 80,303 no-maintenance records and 19,697 maintenance records. Accuracy alone may hide missed maintenance cases.

- Temperature has 14,000 missing values (14%). Median temperature is similar across machines, so median imputation is used rather than dropping these records. The median is fitted using training rows only, independently within each CV fold.

- Vibration has 6,703 negative readings. The EDA treats these as sign errors and corrects them using absolute values. Plausible extreme temperature and vibration readings are retained because they may indicate abnormal conditions.

- Humidity, pressure and energy consumption have valid ranges and no missing values. Their linear correlation with the target is weak; this does not exclude nonlinear relationships.

- Maintenance proportions are relatively stable over time (about 0.17 to 0.22 per day, around the overall 0.20) and across machines (348 to 433 maintenance rows per machine), so `machine_id` is not used as a feature. Hour and day-of-week features were explored but excluded because they showed little relationship with the target.

- Anomaly flag, machine status, remaining life and failure type are strongly related to maintenance. Nonzero downtime risk occurs exactly when the anomaly flag is 1 in this dataset, so downtime risk is excluded as redundant.

### Feature selection and transformations

The sensor-only experiment uses temperature, vibration, humidity, pressure and energy consumption. The main experiment adds machine status, anomaly flag, predicted remaining life and failure type. Timestamp is used for chronological splitting and machine ID for identification, not as input features. The team explored hour/day-of-week features but did not retain them. The preprocessing is written in `src/preprocessing.py` (class `MachinePreprocessor`, with settings read from the `preprocessing` block of `config.json`). The pipeline corrects vibration, imputes numerical missing values, one-hot encodes machine status and failure type with unknown categories ignored, and standardises numerical features for Logistic Regression only. Trees do not require scaling. All learned preprocessing is fitted inside each model's scikit-learn Pipeline, avoiding validation/test statistics entering the training process.

### Data ingestion and split

`data_loader.py` imports the CSV into SQLite, queries the readings, checks columns and labels, sorts by timestamp and performs an 80/20 chronological split. SQLite is in memory by default; this is SQL-based ingestion, not permanent storage. The current dataset has unique timestamps, giving 80,000 training and 20,000 test rows. Five-fold expanding-window TimeSeriesSplit uses only training rows. The later test period is excluded from model fitting and hyperparameter tuning and is used for final evaluation. The current training implementation rejects repeated timestamps because grouped time-series CV is not implemented.

## Model choice and optimisation

### Logistic Regression
- **Reason for selection:** Simple and interpretable baseline to determine whether a linear decision boundary is sufficient.
- **Tuning approach:** GridSearchCV over regularisation strength (`C`) and class weight, initially optimising recall and later F1 score.
- **Selected settings:** `C=100`, `class_weight=None`.

### Decision Tree
- **Reason for selection:** Captures nonlinear relationships and provides interpretable decision rules.
- **Tuning approach:** GridSearchCV over tree depth, minimum samples per leaf and class weight to maintain performance while controlling model complexity.
- **Selected settings:** `max_depth=3`, `min_samples_leaf=1`, `class_weight=None`.

### Random Forest
- **Reason for selection:** Investigates whether combining multiple trees improves performance and robustness compared to a single Decision Tree.
- **Tuning approach:** RandomizedSearchCV with 20 candidates to identify a computationally efficient configuration while maintaining classification performance.
- **Selected settings:** `n_estimators=5`, `max_depth=5`, `min_samples_leaf=1`, `max_features=0.5`, `class_weight=None`.
- **Optimisation outcome:** Reduced the number of trees from 100 to 5 (95% reduction) while maintaining the same validation F1 score. The selected configuration had the lowest mean fitting time among the perfect-scoring candidates.

### Reusability and Reproducibility

All three models share the same `ModelTrainer` class for pipeline construction, training, tuning, prediction and model saving. Model-specific settings are defined in JSON configuration files to minimise code duplication and allow easy modification without changing the training logic.

A fixed random state of 42 and consistent cross-validation settings are used to support reproducibility and fair model comparison.

### Metrics

Recall measures how many maintenance cases are detected; false negatives may lead to missed maintenance and downtime. Precision measures how many maintenance alerts are correct; false positives may waste maintenance resources. F1 balances precision and recall, so it is the primary tuning metric in the main configuration. Balanced accuracy addresses class imbalance; accuracy, average precision and confusion matrices provide additional context. Fold-level training and validation scores are used to assess bias and variance. Feature rankings use absolute Logistic Regression coefficients or impurity-based tree importance; magnitudes from different model types are not directly comparable and do not establish causation.

### Results

#### Cross-validation results

The following scores are averaged across five `TimeSeriesSplit` folds using the training data.

**Logistic Regression**
- Baseline: Recall = 91.71%, Precision = 100%, F1 = 95.67%.
- Tuned: Recall = 99.87%, Precision = 99.97%, F1 = 99.92%.

**Decision Tree**
- Both baseline and tuned models achieved 100% recall, precision and F1.

**Random Forest**
- Both baseline and tuned models achieved 100% recall, precision and F1.

Tuning improved Logistic Regression's ability to detect maintenance cases, while Decision Tree and Random Forest maintained their perfect validation performance with reduced model complexity.

The tuned validation scores use the same folds as hyperparameter selection and therefore do not represent an independent final evaluation.

#### Held-out test results

All three tuned models were evaluated on 20,000 reserved test records and achieved:

- Accuracy: 100%
- Balanced accuracy: 100%
- Precision: 100%
- Recall: 100%
- F1 score: 100%
- Average precision: 100%

Each model correctly classified all 16,019 no-maintenance records and 3,981 maintenance records, with no false positives or false negatives.

Detailed results are available in `outputs/<model>/tune/<run_id>/test/test_metrics.json` for each tuned model.

#### Feature importance

The most important features identified by each tuned model are listed below in descending order of importance.

**Logistic Regression**
- Machine status = 2 (160.68)
- Machine status = 1 (73.57)
- Machine status = 0 (73.32)
- Predicted remaining life (72.56)
- Failure type = Normal (35.72)

**Decision Tree**
- Machine status = 2 (0.456)
- Anomaly flag (0.442)
- Predicted remaining life (0.102)

All other features have zero importance in the tuned Decision Tree.

**Random Forest**
- Anomaly flag (0.349)
- Machine status = 2 (0.208)
- Predicted remaining life (0.139)
- Failure type = Normal (0.115)
- Machine status = 1 (0.112)

The derived condition indicators consistently rank higher than the raw sensor features, supporting the findings from EDA.

Logistic Regression uses absolute coefficient values, while Decision Tree and Random Forest use impurity-based feature importance. Therefore, the importance values should not be directly compared across different model types.

Detailed feature rankings are saved in `outputs/<model>/tune/<run_id>/test/feature_importance.csv`.

#### Sensor-only experiment

To investigate the contribution of the derived condition indicators, all three baseline models were also trained using only five sensor features: temperature, vibration, humidity, pressure and energy consumption.

The mean validation scores are:

- **Logistic Regression:** Recall = 12.37%, Precision = 98.11%, F1 = 21.96%.
- **Decision Tree:** Recall = 50.12%, Precision = 45.63%, F1 = 47.77%.
- **Random Forest:** Recall = 40.75%, Precision = 99.29%, F1 = 57.78%.

Compared to the nine-feature experiment, all three models performed considerably worse without the derived indicators. They missed approximately half or more of the actual maintenance cases.

This demonstrates that the high performance in the main experiment relies heavily on the additional machine-condition indicators. The sensor-only experiment can be reproduced using `config_sensor_only.json`.

### Model selection

The tuned Decision Tree (maximum depth 3) is the recommended final model. It achieves the same perfect validation and test scores as the tuned Random Forest, but a single shallow tree is simpler to interpret and requires no ensemble of trees. Logistic Regression is also competitive after tuning, but its validation F1 is slightly lower. The preference for the Decision Tree is based on validation performance and model simplicity, with the held-out scores supporting the comparison. This does not establish that the Decision Tree will outperform the other models on new real-world data.

### Limitations

The target is exactly reproduced in this dataset by `(machine_status == 2) OR (anomaly_flag == 1) OR (predicted_remaining_life < 20)`. This explains the unusually high performance. Using derived features is appropriate only if they are available before the maintenance decision and not generated from the target or future information. The lecturer confirmed that these derived columns are available before the maintenance decision, so they are used as inputs. The models may therefore be learning an existing maintenance decision rule rather than forecasting future failures. The sensor-only experiment shows how performance changes when the derived indicators are unavailable. The EDA notebook explores the full dataset, so the held-out labels were visible during exploratory analysis even though the model fitting and tuning did not use test rows. This limits how strongly the evaluation can be described as completely untouched. The current task predicts maintenance labels for later readings of existing machines, not necessarily unseen machines or future failures at a specified prediction horizon. The perfect scores should not be interpreted as guaranteed real-world predictive performance.

## Outputs

- `saved_model/<model>/<stage>/<run_id>.joblib`: fitted preprocessing and classifier.
- `outputs/<model>/<stage>/<run_id>/`: CV metrics, configuration snapshot, fold metrics, validation predictions, confusion matrix, training/validation comparison and tuning search results where applicable.
- `outputs/<model>/<stage>/<run_id>/test/`: test metrics, predictions, confusion matrix and feature importance CSV/chart.
- `outputs/test_comparison_<stage>_<timestamp>.csv`: held-out scores with run IDs for the requested model(s). Sensor-only comparisons are saved in `outputs/sensor_only/`.
- `outputs/training.log`: execution log.
- `saved_model/sensor_only/` and `outputs/sensor_only/`: sensor-only experiments.