# Predictive Maintenance: Remaining Useful Life (RUL) Prediction

**Project type:** Machine Learning --- Regression\
**Dataset:** NASA C-MAPSS Turbofan Engine Degradation Simulation Data\
**Recommended starting subset:** FD001\
**Primary objective:** Predict the number of operating cycles an engine
can continue running before its end-of-life point in the dataset.

------------------------------------------------------------------------

## 1. Project Overview

Industrial equipment gradually degrades while operating. Unexpected
failures can cause downtime, production losses, repair costs, and safety
risks. Predictive maintenance uses data from sensors and operating
conditions to estimate when equipment may need maintenance.

This project develops a regression model that estimates **Remaining
Useful Life (RUL)** from historical turbofan-engine sensor data. RUL is
expressed in **operating cycles** for this dataset, not directly in
hours or days.

The project will include: - Loading and understanding the NASA C-MAPSS
files. - Preparing sensor data and creating RUL target values. -
Exploring sensor trends and relationships. - Training and comparing
regression models. - Evaluating performance using R², RMSE, and MAE. -
Predicting RUL for engines in the provided test set. - Building an
optional Streamlit dashboard for interactive predictions and
visualizations. - Discussing how predictions could inform maintenance
planning and the limitations of using simulated data.

> **Important:** This is a research/educational demonstration using
> simulated turbofan data. It is not a certified safety system and
> should not be used to make real-world maintenance decisions without
> validation on appropriate real equipment data.

## 2. Problem Statement

Given engine operating settings and sensor measurements observed over
operating cycles, predict the remaining useful life of the engine.

### Machine-learning task

This is a **supervised regression** problem: - **Inputs (features):**
Engine operating settings and sensor measurements, optionally with
cycle-derived features. - **Target:** Remaining useful life in cycles. -
**Output:** A non-negative numerical estimate of remaining cycles.

### Project success criteria

The assigned target is to achieve **R² greater than 0.70 or a low
RMSE**, demonstrate time-to-failure/RUL predictions, and discuss
maintenance scheduling implications.

Treat these as evaluation goals, not guaranteed results. Report the
actual scores obtained from a properly held-out evaluation. R² can be
negative if a model performs worse than predicting the mean.

## 3. Dataset Contents

The downloaded folder shown for this project contains the following
files:

``` text
Damage Propagation Modeling.pdf
readme.txt
RUL_FD001.txt
RUL_FD002.txt
RUL_FD003.txt
RUL_FD004.txt
test_FD001.txt
test_FD002.txt
test_FD003.txt
test_FD004.txt
train_FD001.txt
train_FD002.txt
train_FD003.txt
train_FD004.txt
```

### Which files should be used first?

Start with **FD001 only**. It is the simplest of the four standard
subsets and keeps the first version of the project manageable. Once the
pipeline works, other subsets can be explored as an extension.

  -----------------------------------------------------------------------
  File                                Purpose
  ----------------------------------- -----------------------------------
  `train_FD001.txt`                   Training trajectories for FD001
                                      engines. Each engine's training
                                      trajectory runs to its recorded
                                      end-of-life point. Used to derive
                                      training RUL labels.

  `test_FD001.txt`                    Partial trajectories for FD001 test
                                      engines. Each engine stops before
                                      its final end-of-life point. Used
                                      to generate predictions.

  `RUL_FD001.txt`                     Ground-truth RUL for each
                                      corresponding test engine at the
                                      end of its provided test
                                      trajectory. Use this for final
                                      test-set evaluation.

  `readme.txt`                        Dataset documentation and
                                      information about columns/format.
                                      Read this first.

  `Damage Propagation Modeling.pdf`   Research background document
                                      included in the download.

  `train_FD002.txt` /                 Training, partial test
  `test_FD002.txt` / `RUL_FD002.txt`  trajectories, and test RUL for
                                      FD002.

  `train_FD003.txt` /                 Corresponding files for FD003.
  `test_FD003.txt` / `RUL_FD003.txt`  

  `train_FD004.txt` /                 Corresponding files for FD004.
  `test_FD004.txt` / `RUL_FD004.txt`  
  -----------------------------------------------------------------------

The standard C-MAPSS text files are whitespace-separated and typically
have **26 columns**: 1. Engine/unit identifier 2. Operating cycle 3--5.
Three operating settings 6--26. Twenty-one sensor measurements

The files may have trailing whitespace, so use a whitespace-aware parser
rather than assuming a single space between fields.

### Important distinction: train versus test RUL

-   **Training RUL:** Derive it for every training row by subtracting
    the row's cycle from that engine's maximum training cycle.
-   **Test RUL:** `RUL_FD001.txt` provides one ground-truth value per
    test engine, representing the RUL at the end of that engine's
    partial test trajectory. To evaluate predictions for the test set,
    add this value to the maximum cycle in the corresponding test
    trajectory to obtain the implied final cycle, then subtract each
    test row's cycle if you want labels for all test rows. For the main
    benchmark, it is common to predict using the last available row for
    each test engine and compare with the provided RUL value.

Do not calculate the test RUL as if the last observed test cycle were
the failure cycle; the test engines are intentionally censored before
failure.

## 4. RUL Target Definition

For training engine (i), let (C_i\^{`\max`{=tex}}) be its last recorded
training cycle and let (c) be the current row's cycle:

\[ RUL\_{i,c} = C_i\^{`\max`{=tex}} - c \]

Example: if an engine's last training cycle is 200, then its RUL at
cycle 150 is 50 cycles.

Some implementations use a **capped RUL target**, for example:

\[ RUL\_{`\text{capped}`{=tex}} = `\min`{=tex}(RUL, 125) \]

A cap can reduce the influence of early-life rows where degradation
signals may be weak. Treat the cap as an experiment: document the chosen
cap and compare it against an uncapped target if time allows. Do not mix
capped training targets with uncapped evaluation targets without clearly
explaining the difference.

## 5. Planned Workflow

1.  **Understand the data:** Read `readme.txt`; inspect row counts,
    column counts, engine counts, cycle ranges, and missing values.
2.  **Load data:** Parse the selected FD001 files as
    whitespace-delimited tables and assign column names.
3.  **Explore data:** Plot selected sensor values over cycles for a few
    engines; inspect distributions and correlations.
4.  **Create labels:** Derive training RUL from each training engine's
    final cycle.
5.  **Prepare features:** Use operating settings and useful sensor
    columns. Remove constant or near-constant sensors only after
    inspecting them and documenting the decision.
6.  **Split carefully:** Use engine-level validation, not a random split
    of individual rows. Rows from the same engine are related, so random
    row splitting can cause leakage and overly optimistic scores.
7.  **Preprocess:** Fit scalers or other transformations only on the
    training portion. Apply the same fitted transformation to
    validation/test data.
8.  **Train baselines:** Begin with a simple baseline such as predicting
    a constant/mean RUL or a linear model, then try Random Forest and
    Gradient Boosting models.
9.  **Tune fairly:** Select features and hyperparameters using
    training/validation data only.
10. **Evaluate:** Report R², RMSE, and MAE. Plot actual versus predicted
    values and residuals.
11. **Test-set inference:** For each test engine, use its last available
    row to predict RUL and compare against the corresponding value in
    `RUL_FD001.txt`.
12. **Build dashboard:** Present a model summary, per-engine RUL
    predictions, sensor trends, and clearly labelled illustrative
    maintenance-priority bands.
13. **Document:** Record setup, dataset provenance, experiment settings,
    results, limitations, and how to reproduce the work.

## 6. Evaluation Metrics

### R² (coefficient of determination)

R² compares the model against a baseline that predicts the mean target.
A value closer to 1 is generally better. A score above 0.70 is the
assignment's goal, but results depend on validation design, features,
target definition, and model choice. R² may be negative.

### RMSE (root mean squared error)

RMSE measures error in the same unit as the target: **operating
cycles**. Larger errors receive more weight because residuals are
squared before averaging.

### MAE (mean absolute error)

MAE is the average absolute difference between predicted and true RUL,
also in operating cycles. It is often easier to explain to a
non-technical audience.

Always state which split the metric belongs to (validation or test), and
never present training performance as proof of generalization.

## 7. Candidate Models

Start with a small, explainable model comparison rather than building
too much at once.

  -----------------------------------------------------------------------
  Model                   Role                    Notes
  ----------------------- ----------------------- -----------------------
  Mean/constant baseline  Minimum reference point Shows whether ML
                                                  improves on a naive
                                                  prediction.

  Linear Regression       Simple baseline         Easy to interpret but
                                                  may not capture complex
                                                  degradation patterns.

  Random Forest Regressor Strong initial          Handles nonlinear
                          nonlinear model         relationships and
                                                  interactions with
                                                  limited feature
                                                  engineering.

  Gradient Boosting       Additional candidate    Can perform well on
  Regressor                                       tabular features; tune
                                                  carefully.

  Optional advanced model Extension               XGBoost, LightGBM, or a
                                                  sequence model can be
                                                  explored only after the
                                                  baseline pipeline is
                                                  correct and
                                                  reproducible.
  -----------------------------------------------------------------------

Choose the final model based on validation results, not on which
algorithm sounds most advanced.

## 8. Feature Engineering Ideas

Begin with the original operating settings and sensor measurements.
Potential extensions include: - Rolling mean or rolling standard
deviation of sensor readings. - Recent change/slope in selected sensor
readings. - Cycle number or normalized cycle features, if justified and
validated. - Removing constant sensors. - A capped RUL target. -
Comparing raw sensor features with engineered features.

Any rolling or time-window features must be computed within each
engine's sequence and ordered by cycle. Avoid using future readings to
predict an earlier cycle.

## 9. Suggested Dashboard

A Streamlit dashboard can make the project easier to demonstrate.

Suggested sections: 1. **Project overview:** Problem, dataset subset,
and chosen model. 2. **Model performance:** R², RMSE, and MAE on the
declared evaluation split. 3. **Engine selector:** Select an engine ID
and show its predicted RUL at the last observed cycle. 4. **Sensor
trends:** Plot selected sensor values against operating cycles. 5.
**Prediction table:** Engine ID, last observed cycle, predicted RUL, and
(where available for evaluation) true RUL. 6. **Maintenance planning
illustration:** Example categories such as "inspect soon" or "monitor,"
with thresholds explicitly labelled as demo assumptions, not engineering
recommendations.

A dashboard should not imply that the model can identify a specific
component failure unless the dataset and model support that claim.

## 10. Recommended Folder Structure

Keep the downloaded source dataset separate from code, model artifacts,
reports, and generated plots. A clean project structure is:

``` text
predictive-maintenance-rul/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── data/
│   ├── raw/
│   │   └── NASA_CMAPSS/
│   │       ├── readme.txt
│   │       ├── Damage Propagation Modeling.pdf
│   │       ├── train_FD001.txt
│   │       ├── test_FD001.txt
│   │       ├── RUL_FD001.txt
│   │       ├── train_FD002.txt
│   │       ├── test_FD002.txt
│   │       ├── RUL_FD002.txt
│   │       ├── train_FD003.txt
│   │       ├── test_FD003.txt
│   │       └── RUL_FD003.txt
│   └── processed/
│       └── (generated cleaned/feature datasets; do not edit raw files)
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_preprocessing_and_labels.ipynb
│   ├── 03_model_training_and_validation.ipynb
│   └── 04_test_predictions_and_evaluation.ipynb
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
│
├── models/
│   └── (saved model and preprocessing pipeline; generated after training)
│
├── reports/
│   ├── figures/
│   │   └── (generated plots)
│   └── results/
│       └── (metrics and prediction tables)
│
├── app/
│   ├── streamlit_app.py
│   └── components.py
│
└── tests/
    ├── test_data_loader.py
    ├── test_rul_calculation.py
    └── test_preprocessing.py
```

### Folder responsibilities

-   `data/raw/`: Original downloaded files, kept unchanged.
-   `data/processed/`: Cleaned or engineered data generated by the
    pipeline.
-   `notebooks/`: Exploration and experiments; production logic should
    eventually move into `src/`.
-   `src/`: Reusable Python modules for loading, preprocessing,
    training, evaluation, and prediction.
-   `models/`: Saved fitted model and any preprocessing pipeline
    required for inference.
-   `reports/figures/`: Visualizations used in the report or
    presentation.
-   `reports/results/`: Metrics, experiment summaries, and prediction
    outputs.
-   `app/`: Streamlit interface.
-   `tests/`: Checks that parsing and target creation behave correctly.

You do not need to create every file on day one. Start with the README,
requirements file, data loader, RUL calculation, and a single training
script. Add the rest as the project grows.

## 11. Suggested Python Environment

Recommended: Python 3.10 or 3.11 in a virtual environment.

Potential `requirements.txt`:

``` text
numpy
pandas
matplotlib
seaborn
scikit-learn
joblib
streamlit
```

Install dependencies from the project root:

``` bash
python -m venv .venv
```

Windows Command Prompt:

``` bat
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

PowerShell:

``` powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation due to execution policy, use Command
Prompt or run the environment's Python executable directly. Do not
change system-wide security settings just to activate the environment.

## 12. Reproducibility and Data Leakage Rules

-   Keep the raw downloaded files unchanged.
-   Set and record random seeds where applicable.
-   Split validation data by engine ID, not by randomly splitting rows.
-   Fit preprocessing transformations on training data only.
-   Use the provided test RUL labels only for final evaluation, not for
    training or hyperparameter selection.
-   Align predictions with test engine IDs and the row order of
    `RUL_FD001.txt`.
-   Save the final model, preprocessing pipeline, feature list, and
    evaluation results together.
-   Record the exact target definition, including whether RUL was
    capped.
-   Compare models on the same validation split.
-   Report limitations and unexpected results honestly.

## 13. Maintenance Scheduling Interpretation

RUL predictions can be translated into illustrative planning categories,
for example: - Higher predicted RUL: continue monitoring. - Intermediate
predicted RUL: plan an inspection. - Low predicted RUL: prioritize
review by qualified maintenance staff.

Thresholds must be selected for the use case and validated against the
costs of missed failures and unnecessary maintenance. A predicted RUL is
an estimate, not a guaranteed countdown to failure.

## 14. Expected Deliverables

At completion, aim to submit: 1. Source code and setup instructions. 2.
A clear dataset and preprocessing description. 3. At least three model
comparisons, including a baseline. 4. Validation metrics and test-set
metrics, reported separately. 5. Plots of sensor trends and
actual-versus-predicted RUL. 6. Per-engine test predictions. 7. Optional
Streamlit dashboard. 8. A short report discussing methods, results,
limitations, and maintenance implications. 9. A reproducible README and
requirements file.

## 15. Suggested Development Milestones

**Milestone 1 --- Dataset understanding:** Read the dataset notes, load
FD001, verify dimensions, and inspect a few engine trajectories.

**Milestone 2 --- Labels and baseline:** Calculate training RUL and
create a simple baseline model.

**Milestone 3 --- Model comparison:** Train and validate Linear
Regression, Random Forest, and Gradient Boosting using engine-level
validation.

**Milestone 4 --- Test evaluation:** Generate predictions for the final
row of each test engine and evaluate them against `RUL_FD001.txt`.

**Milestone 5 --- Dashboard:** Display predictions, metrics, and sensor
graphs.

**Milestone 6 --- Final documentation:** Record results, explain the
chosen model, and prepare the presentation.

## 16. Final Notes

-   Begin with FD001; do not mix all four subsets into the first
    experiment.
-   Read the included `readme.txt` because it documents the original
    dataset format.
-   Keep data paths configurable rather than hardcoding a personal
    Windows path.
-   Do not claim a score until the model has actually been trained and
    evaluated.
-   Treat dashboard maintenance categories as demonstrations, not
    validated operational thresholds.
-   Keep large raw datasets and generated model files out of version
    control unless there is a specific reason and permission to include
    them.

**The first practical task:** create the folder structure, copy the
downloaded NASA files into `data/raw/NASA_CMAPSS/`, read the included
dataset `readme.txt`, and then implement the FD001 data loader.
