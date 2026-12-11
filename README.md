## cycle-tracking

A machine learning pipeline that classifies menstrual cycle phase (Menstrual, Follicular, Fertility or Luteal) from daily wearable, hormone and self-report data. It compares all seven combinations of the three data sources to measure what each one adds. The data covers 42 participants and 3,694 participant-days from the public mcPHASES dataset [1].

See the full [project report](https://virginiacsn.github.io/projects/cycle-tracking/).

> The dataset is not included in this repository. Access requires a PhysioNet account and a signed data use agreement (see [Data](#data)).

### Methods

Each script reads the output of the one before it, starting from the raw dataset files.

```text
data/raw/*.csv
   │
   ├─ 1. Build dataset   src/dataset.py
   ├─ 2. Quality control src/qc.py
   ├─ 3. Build features  src/features.py
   ├─ 4. Train models    src/modeling/train.py
   └─ 5. Plot results    src/plots.py
   │
models/ and reports/figures/
```

1. **Build dataset:** cleans each source, sets implausible readings to missing and merges everything into one row per participant-day. Only the 2022 study interval is used.
2. **Quality control:** removes days with less than 10 hours of wear and participants with fewer than 30 valid days. It also logs missing data, outliers and highly correlated features.
3. **Build features:** writes one table per data source.
4. **Train models:** tunes and trains logistic regression and XGBoost on every combination of sources, then tests them on participants the models have not seen.
5. **Plot results:** draws model performance, confusion matrices and SHAP (SHapley Additive exPlanations) values, which show how much each feature contributes to a prediction.

### Getting started

**Requirements:** Python 3.14.3, [pipenv](https://pipenv.pypa.io/) and the mcPHASES files in `data/raw/` (see [Data](#data)).

Install the dependencies and the `src` package:

```bash
pipenv install
pipenv run pip install -e .
```

Run the pipeline in order:

```bash
pipenv run python -m src.dataset
pipenv run python -m src.qc
pipenv run python -m src.features
pipenv run python -m src.modeling.train all
pipenv run python -m src.plots
```

The quality control step exits with code 1 when it logs warnings, but still saves its output. At the end, metrics are in `models/results/`, trained models in `models/pkl/` and figures in `reports/figures/`.

### Usage

Dataset names join the sources with underscores in alphabetical order: `fitbit`, `fitbit_hormones`, `fitbit_hormones_selfreports` and so on.

Train a single combination, or predict phases with a trained model:

```bash
pipenv run python -m src.modeling.train main fitbit_hormones
pipenv run python -m src.modeling.predict fitbit_hormones xgboost
```

Plot the confusion matrix and SHAP values for one combination:

```bash
pipenv run python -m src.plots --dataset fitbit_hormones_selfreports
```

Check for overfitting. `gap` and `best-params` read saved results, while the other two commands fit new models:

```bash
pipenv run python -m src.modeling.diagnostics gap
pipenv run python -m src.modeling.diagnostics best-params
pipenv run python -m src.modeling.diagnostics learning-curve fitbit --model logreg
pipenv run python -m src.modeling.diagnostics validation-curve fitbit --model xgboost
```

Lint and format the code:

```bash
pipenv run ruff check --fix .
pipenv run ruff format .
```

### Project structure

```text
├── Pipfile                 # Python version and pipenv dependencies
├── pyproject.toml          # Package metadata, dependencies and ruff settings
├── data/
│   ├── raw/                # Original mcPHASES files, never edited
│   ├── interim/            # Intermediate files
│   ├── processed/          # Tables written by the pipeline
│   └── external/           # Third-party files
├── models/
│   ├── pkl/                # Trained models
│   └── results/            # Metrics per dataset and run log (runs.jsonl)
├── reports/figures/        # Quality control, results and diagnostics figures
└── src/
    ├── config.py           # Paths and logger
    ├── dataset.py          # Raw files to one row per participant-day
    ├── qc.py               # Filters and data quality checks
    ├── features.py         # Feature tables for each data source
    ├── plots.py            # Result and diagnostic figures
    └── modeling/
        ├── classifiers.py  # Model definitions and Optuna search
        ├── train.py        # Participant split, training and metrics
        ├── predict.py      # Predictions from a trained model
        ├── diagnostics.py  # Overfitting checks
        └── reporting.py    # Logging helpers
```

### Data

- **Source:** mcPHASES version 1.0.0 by Lin et al. (2025), hosted on [PhysioNet](https://doi.org/10.13026/zx6a-2c81) [1].
- **License:** [PhysioNet Restricted Health Data License 1.5.0](https://physionet.org/content/mcphases/1.0.0/).
- **Location:** request access on PhysioNet, then place the CSV files in `data/raw/`.

The pipeline uses these raw files:

| Source                    | Files                                                                            |
| ------------------------- | -------------------------------------------------------------------------------- |
| Hormones and self-reports | `hormones_and_selfreport.csv`                                                    |
| Heart                     | `heart_rate.csv`, `heart_rate_variability_details.csv`, `resting_heart_rate.csv` |
| Sleep and breathing       | `sleep.csv`, `respiratory_rate_summary.csv`                                      |
| Activity                  | `active_minutes.csv`, `exercise.csv`, `steps.csv`, `demographic_vo2_max.csv`     |
| Temperature               | `computed_temperature.csv`, `wrist_temperature.csv`                              |

It writes these tables to `data/processed/`:

| File                       | Contents                                     |
| -------------------------- | -------------------------------------------- |
| `interday.csv`             | One row per participant-day, all sources     |
| `interday_qc.csv`          | The same table after quality control         |
| `interday_fitbit.csv`      | Wearable features                            |
| `interday_hormones.csv`    | Hormone features                             |
| `interday_selfreports.csv` | Self-report features                         |
| `predictions.csv`          | Predicted phases from the prediction command |

### References

1. Lin et al. (2025). [mcPHASES: A Dataset of Physiological, Hormonal, and Self-reported Events and Symptoms for Menstrual Health Tracking with Wearables (version 1.0.0)](https://doi.org/10.13026/zx6a-2c81). _PhysioNet_.

### Acknowledgements

Project layout based on [Cookiecutter Data Science](https://cookiecutter-data-science.drivendata.org/).
