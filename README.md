# Baseline Predictive Pipeline -- ETAI

This is the **starting point** for your semester project: a small but *complete* predictive pipeline -- every piece a real project needs (entry point, config, data loading, preprocessing, model, evaluation), just kept as simple as possible for now.

The task: predict two-year recidivism using ProPublica's COMPAS
dataset -- the data behind a real 2016 investigation into a risk-
assessment algorithm actually used by US courts to help inform bail and sentencing decisions. See `data/README.md` for the full problem description and a complete data dictionary before you start.

It has some **deliberately weak spots**. Part of your work this
semester is finding them and making them better -- see the pipeline progress table below, which tracks what changes and why as the weeks
go on.

## Project structure

```
.
├── main.py                  # entry point: run the whole pipeline
├── config.yaml               # all tunable settings live here
├── requirements.txt
├── src/
│   ├── data.py               # loading
│   ├── preprocessing.py      # row-preserving cleaning (incl. domain-rule checks), training-only de-duplication, deployable preprocessing pipeline, and the split that locks the final test set away (week 4)
│   ├── model.py               # model construction
│   ├── evaluate.py           # stratified k-fold cross-validation, out-of-fold report + fairness check (week 4)
│   └── results.py            # saves each run's report to disk
├── results/                  # created automatically -- one file per run (not tracked in git)
└── data/
    ├── compas_two_year_recidivism.csv
    └── README.md              # problem description + full data dictionary
```

## Pipeline progress

This table is updated after each practical class, so you can always see what changed in the pipeline and why -- it's a running log, not a fixed syllabus.

| Week | Practical class focus | Added to the pipeline |
|------|------------------------|------------------------|
| 2 | Introduction & baseline pipeline | Initial version: project structure, a single naive train/test split (no cross-validation), minimal preprocessing (drop rows with missing values, one-hot encode categoricals), logistic regression baseline, a first (deliberately simple) fairness check comparing our model's and COMPAS's own false-positive rate by race, train-vs-test accuracy reporting (to start spotting overfitting), and each run's full report saved automatically to `results/` |
| 3 | EDA + preprocessing -- diagnose the data, then fix it | `src/data_diagnostics.py` (missingness-mechanism test via chi-square + Cramér's V, domain-rule invalid-value detection, two-way duplicate check) and `src/preprocessing.py` (leak-safe category cleanup, mechanism-matched imputation with `_was_missing` indicators for MNAR columns, a deployable `ColumnTransformer`, **and** the train/test split itself, all in the one file rather than split across two) replace the old naive `dropna()`/`pd.get_dummies()` preprocessing; encoder/scaler pair (target encoding + standard scaling) chosen by an empirical grid over 15 repeated splits, checked against the runner-up with a paired comparison so the win isn't just noise; three redundant columns (found via correlation + VIF) dropped; `config.yaml` gains `diagnostics` and `preprocessing` sections -- see "Preprocessing decisions" below. Threshold-independent metrics (ROC-AUC/PR-AUC) and a calibration check are deliberately **not** added yet -- not yet |
| 4 | Preprocessing inside the pipeline + cross-validation -- evaluating a model honestly | A **locked final test set** (20%, stratified, seed 42) is set aside by `split_dev_test()` (replaces `split_train_test()`) and never scored; models are now judged by **stratified 5-fold cross-validation** of the whole pipeline (preprocessing + model) on the development set, reported per fold with mean ± std and the train-validation gap; the classification report and fairness check now use out-of-fold predictions; target encoding switched to scikit-learn's cross-fitting `TargetEncoder` (a row's own label never leaks into its own encoding), encoder/scaler set by hand in `config.yaml` (target encoding + robust scaling, reasons in the comments); **two fixes** in `clean_dataset()`: genuine `NaN`s in categorical columns were being turned into the string `"nan"` (a fake category), so 229 `c_charge_degree` gaps were never imputed or flagged -- fixed in `config.yaml` alone: `"nan"` added to `diagnostics.placeholder_tokens` (the category cleanup's last step turns listed tokens into `NaN`, after its text conversion); and it no longer drops rows -- de-duplication moved to a separate, training-only `drop_duplicate_rows()` (run before the dev/test split), so the same cleaning can run on new data where every row needs a prediction; `src/data_diagnostics.py` removed -- its one cleaning function (`flag_invalid_values`) moved into `preprocessing.py`, and the EDA-only checks (missingness test, duplicate counts) live in the EDA notebooks, not in every pipeline run; `dummy` (majority-class) model added as the floor to beat, and `random_forest` registered (sensible defaults, untuned); the final model is refit on the whole development set after CV; `config.yaml` gains `test_set` and `cv` sections -- see "Model evaluation" below | | 5 | Hyperparameter tuning | Added Optuna tuning and nested cross-validation. Final hyperparameters are selected on the development set; the test set remains locked. |
| 6 | Ensembles and feature engineering | Added Oblique Random Forest and AdaBoost. Compared tuned ensembles using nested CV and tested three engineered features with Random Forest, AdaBoost and logistic regression. |
| 7 | Boosting, multiple metrics and scoreboard | Added Gradient Boosting, HistGradientBoosting and Gaussian Naive Bayes. Reported eight metrics, tuned using ROC-AUC, and saved results in results/runs.csv. Evaluated all nine models, with 30-trial nested CV for the eight learned models. |
| 8 | XGBoost and feature selection | Added XGBoost and a vote-based feature selector inside the pipeline. Compared tuned XGBoost with and without feature selection on the same five outer folds. |

## Preprocessing decisions

*(Written straight from the diagnosis in `Practical/W3/notebooks/01_eda_introduction.ipynb`; the preprocessing walkthrough is in `Practical/W4/notebooks/02_preprocessing.ipynb`. This is the summary.)*

| Column(s) | Issue found | Mechanism | What was done |
|---|---|---|---|
| `age` | 2.0% missing | MCAR | median impute, no indicator needed |
| `juv_fel_count` | 3.0% missing | MCAR | median impute, no indicator needed |
| `priors_count` | ~7% missing (incl. placeholder tokens) | MNAR -- tied to `age_cat` | median impute + `priors_count_was_missing` flag |
| `c_charge_degree` | 3.2% missing | MNAR -- tied to `age_cat` | mode impute + `c_charge_degree_was_missing` flag |
| `race` | ~1% missing (placeholder tokens) | MCAR | mode impute, no indicator (excluded from model features anyway) |
| `sex` | ~1.5% missing (incl. placeholder tokens) | MCAR | mode impute, no indicator needed |
| `age`, `decile_score`, `juv_fel_count`, `priors_count` | invalid values (out-of-range or negative) | domain rule | converted to `NaN` before imputation |
| `sex` / `race` / `c_charge_degree` / `score_text` | inconsistent category spelling (casing, whitespace, abbreviations) | data entry | canonicalized to one spelling per category |
| whole rows | 72 exact-duplicate rows, all sharing a repeated `id` | data entry | dropped, kept first occurrence |
| `prior_offenses`, `age_in_months`, `juvenile_total` | redundant with other columns (correlation r=1.00, or -- for `juvenile_total` -- an exact sum caught only by VIF) | multicollinearity | dropped |

**Encoder/scaler pair:** chosen by hand in `config.yaml` -- **target encoding** (compact, informative and **robust scaling** (median/IQR, so the few extreme counts don't set the scale). The alternatives (`onehot`/`ordinal`/`count`, `none`/`standard`/`minmax`) are one config change away.


## Environment setup

You only need to do this once per machine.

### macOS / Linux
```bash
python3 -m venv venv                 # creates an isolated Python environment in a folder called "venv"
source venv/bin/activate             # activates it -- packages install here, not system-wide, and stay out of your other projects
pip install -r requirements.txt      # installs the exact packages this project needs, into that environment
```

### Windows -- PowerShell
```powershell
python -m venv venv                  # creates an isolated Python environment in a folder called "venv"
venv\Scripts\activate                # activates it -- packages install here, not system-wide, and stay out of your other projects
pip install -r requirements.txt      # installs the exact packages this project needs, into that environment
```
If PowerShell blocks the activation script, run this once first:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
```

### Windows -- cmd.exe
Same three steps as above, just with cmd's own activation command:
```cmd
python -m venv venv
venv\Scripts\activate.bat
pip install -r requirements.txt
```

Once the environment is active you'll see `(venv)` at the start of your prompt. To leave it later, run `deactivate` (same command on every OS).

### Every time after the first

Creating the environment and installing packages only needs to happen once, ever. Every other time you sit down to work -- a new terminal window, the next practical class, tomorrow -- you don't repeat any of the steps above. From the project's root folder, you just need to:

**macOS / Linux**
```bash
source venv/bin/activate
python main.py
```

**Windows**
```powershell
venv\Scripts\activate
python main.py
```

That's it -- activate, then run. If you don't see `(venv)` at the start of your prompt, the environment isn't active and `python main.py` may use the wrong Python (or fail to find a package) entirely.

## Environment Troubleshooting

Two Windows issues come up often enough to note here -- if you hit either, this saves you re-diagnosing it from scratch.

**PowerShell blocks the venv activation script, every new terminal.** The `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` line above only fixes it for that one terminal window -- close it and it's back. For a fix that actually sticks across sessions, run this **once**, instead:
```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```
If it still doesn't stick (common on locked-down school/lab machines with a Group Policy that resets it on every logon), skip PowerShell entirely: use **Git Bash** (`source venv/Scripts/activate`) or **cmd.exe** (`venv\Scripts\activate.bat`) instead -- neither is affected by PowerShell's execution policy.

**Windows blocks the terminal/Python from reading or writing files in Documents (or Desktop/Pictures).** Shows up as an "Access is denied" error, or a silent failure to create/update a file, only when the project sits inside one of those folders. Two independent settings can cause this -- check both:
- **Windows Security -> Virus & threat protection -> Manage ransomware protection** -- turn off **Controlled folder access**, or add your terminal/Python/editor to its allowed-apps list.
- **Settings -> Privacy & security -> File system** -- make sure the terminal/Python has access.

## Running the pipeline

With the environment active (see above), from the project's root
folder, on any OS:
```bash
python main.py
```

This loads `config.yaml`, diagnoses and cleans the data (week 3), locks the final test set away, cross-validates preprocessing + model on the development set (week 4), and prints:
- **a per-fold cross-validation table** -- train and validation accuracy for each of the 5 folds, the gap between them, and their mean ± std. Comparing train and validation is how you catch overfitting: if the model looks much better on the data it was trained on than on data it's never seen, it has memorised rather than learned something that generalises.
- a classification report on the out-of-fold predictions
- a false-positive-rate-by-race comparison between our model and COMPAS's own score (same rows)
- the final model -- the same pipeline refit on all development rows (CV estimated how good it is; this is the model itself)
- a reminder of how many rows are in the locked test set -- which is **not** evaluated

All of this is also saved to a timestamped file in `results/` (e.g.`results/run_20260916_143012.txt`), so it doesn't just scroll past in your terminal -- open it later, or change something in `config.yaml` (like the model type) and compare the new file to the last one.
`results/` is created automatically the first time you run the
pipeline, and isn't tracked in git (see `.gitignore`) since it's
generated output, not source.

You're free to improve on this structure or restructure it entirely -- what matters is that your project stays runnable end-to-end with a single command, and that each piece (data, preprocessing, model, evaluation) stays easy to find and change independently.

## Push to GitHub via Terminal

Standard workflow, from the project's root folder, with the venv active:
```bash
git add .
git commit -m "short description of what changed"
git push
```

**If `git push` asks for a password and rejects your normal GitHub password:** GitHub no longer accepts account passwords for git over HTTPS -- you need a **Personal Access Token (PAT)** instead.
1. On GitHub: **Settings -> Developer settings -> Personal access tokens -> Tokens (classic)** -> **Generate new token**, with at least `repo` scope.
2. When `git push` prompts for a password, paste the token instead (username stays your GitHub username).
3. So you're not asked every time: `git config --global credential.helper manager` (Windows, usually already set up by Git for Windows) or `git config --global credential.helper store` (caches it in plaintext -- fine on a personal machine, not a shared one).

Alternative: set up an SSH key once (`ssh-keygen -t ed25519`, then add the public key under **GitHub -> Settings -> SSH and GPG keys**) and use the repo's SSH remote URL (`git@github.com:...`) instead of HTTPS -- no token to manage or renew.

## Dataset

See `data/README.md`.

## Model evaluation

Models were evaluated using stratified 5-fold cross-validation on
5,771 development rows. The same folds were used for all four models.
Preprocessing was fitted inside each fold. The final test set
(1,443 rows) was kept aside and was not evaluated during these runs.

| Model | Historical holdout accuracy | CV accuracy (mean ± std) | CV train–val gap |
|---|---|---|---|
| Dummy | Not recorded | 0.549 ± 0.000 | ≈ 0.000 |
| Logistic regression | 0.657* | 0.672 ± 0.013 | +0.003 |
| Decision tree | Not recorded | 0.610 ± 0.018 | +0.085 |
| Random forest | — | 0.650 ± 0.018 | +0.083 |

*The historical logistic regression result comes from
`results/run_20260922_193822.txt`. Its preprocessing settings were
not recorded in the log, so it cannot be confirmed as the Week 3
recipe. Missing historical results are reported explicitly.

### Interpretation

I trust the cross-validation estimate more than a single holdout score
because it evaluates the pipeline across five splits and reports
variation between folds.
Logistic regression achieved the highest mean validation accuracy
(0.672) and the smallest train–validation gap among the learned models
(0.003), so I retained it in config.yaml.
Decision tree and random forest had larger gaps (0.085 and 0.083),
indicating more overfitting under the current settings.
The historical logistic regression holdout accuracy was 0.657, but
the difference from the current CV score cannot be attributed solely
to cross-validation because preprocessing also changed.
Since only one historical model result was saved, I cannot verify
whether the earlier best-model ranking remained unchanged.

## Preprocessing experiment: median vs mean imputation

I compared median and mean imputation for numeric features using
logistic regression. All other settings were unchanged, including
the five cross-validation folds (random_state: 42).

| Numeric imputation | CV accuracy (mean ± std) | CV train–val gap |
|---|---|---|
| Median | 0.672 ± 0.013 | +0.003 |
| Mean | 0.672 ± 0.013 | +0.003 |

Changing from median to mean imputation produced small changes in
individual fold scores, but no improvement at the reported precision.
Both methods achieved the same rounded mean accuracy, standard
deviation and train–validation gap.
This experiment therefore provides no evidence that mean imputation
improves the current pipeline.
I retained median imputation because it is less sensitive to extreme
numeric values.
The locked test set was not evaluated.

### Hyperparameter tuning

Hyperparameters were selected using Optuna with a seeded TPE sampler
(random_state: 42). Each candidate was evaluated using 5-fold
stratified cross-validation of the whole preprocessing-and-model
pipeline. Decision tree and logistic regression used 30 trials per
study; random forest used 15. Performance was estimated with nested
cross-validation using the same five outer folds for all models.
Preprocessing was refitted within each training fold, and the locked
test set was never used for tuning or evaluation.

Search spaces:
- Decision tree: max_depth 1–20, min_samples_leaf 1–200
  (log scale), criterion gini or entropy.
- Logistic regression: C from 0.0001 to 100 (log scale).
- Random forest: n_estimators 50–150, max_depth in
  [None, 5, 10, 20, 30], min_samples_leaf 1–200 (log scale),
  max_features in ["sqrt", "log2", 0.5, 1.0].

| Model | Default: CV mean ± std | Tuned: nested CV mean ± std | Tuning score (best trial) | Optimism* | Chosen hyperparameters |
|---|---|---|---|---|---|
| Decision tree | 0.610 ± 0.018 | 0.672 ± 0.017 | 0.679 | +0.002 | max_depth=6, min_samples_leaf=101, criterion=gini |
| Logistic regression | 0.672 ± 0.013 | 0.673 ± 0.016 | 0.678 | +0.002 | C=0.071542 |
| Random forest | 0.647 ± 0.016 | 0.680 ± 0.015 | 0.683 | +0.000 | n_estimators=139, max_depth=20, min_samples_leaf=51, max_features=log2 |

*Optimism is the mean inner best score minus the mean outer validation
score within nested CV, as calculated by tuning_report().
Values are rounded to three decimal places.

Tuning improved the decision tree by 0.062 and the random forest by
0.033, both larger than their tuned fold-to-fold standard deviations.
Logistic regression improved by only 0.001, much less than its
standard deviation; tuning regularisation strength offers less
flexibility than tuning tree complexity.
The train–validation gap decreased from 0.085 to 0.013 for the
decision tree and from 0.085 to 0.008 for the random forest.
The highest mean accuracy shifted from default logistic regression
to tuned random forest, although its 0.007 lead over tuned logistic
regression is smaller than the fold-to-fold standard deviations and
does not establish a clear winner.
I would provisionally select random forest and report its nested-CV
accuracy of 0.680 ± 0.015, rather than the best-trial score of 0.683,
because the outer validation rows did not participate in tuning.

Final tuning runs:
- Decision tree: results/run_20261017_212142.txt
- Logistic regression: results/run_20261017_212827.txt
- Random forest: results/run_20261017_213615.txt


## Week 6: Ensembles

All Week 6 tuning experiments used 30 Optuna trials per study,
five inner folds and the same five stratified outer folds
(random_state=42). Preprocessing was fitted within the training
folds. The 1,443 test rows remained locked throughout.

The table below uses the original features, without the three
engineered features. The decision-tree results are retained from
Week 5. Random Forest used 200 trees; its Week 6 search space
replaced the earlier Week 5 search space.

| Model | Default CV accuracy ± std (gap) | Tuned nested-CV accuracy ± std (gap) | Best-trial tuning score | Selected hyperparameters |
|---|---|---|---|---|
| Logistic regression | 0.672 ± 0.013 (+0.003) | 0.673 ± 0.016 (+0.004) | 0.678 | C=0.071542 |
| Decision tree (Week 5) | 0.610 ± 0.018 (+0.085) | 0.672 ± 0.017 (+0.013) | 0.679 | max_depth=6, min_samples_leaf=101, criterion=gini |
| Random Forest | 0.650 ± 0.019 (+0.082) | 0.681 ± 0.015 (+0.009) | 0.683 | n_estimators=200, max_depth=22, min_samples_leaf=42, max_features=0.5 |
| Oblique Random Forest | 0.647 ± 0.011 (+0.114) | 0.679 ± 0.013 (+0.013) | 0.683 | n_estimators=200, tree max_depth=6, tree min_samples_leaf=3, projection n_components=5 |
| AdaBoost | 0.676 ± 0.012 (+0.006) | 0.682 ± 0.017 (+0.004) | 0.684 | estimator max_depth=4, n_estimators=220, learning_rate=0.025081 |

Gap means mean training accuracy minus mean validation accuracy.
Best-trial tuning scores are selection scores, not independent
performance estimates.

AdaBoost has the highest nested-CV mean, but its lead over Random
Forest is only 0.001, much smaller than their fold standard
deviations; this does not establish a clear winner.
I would provisionally choose AdaBoost without the engineered
features and report its nested-CV accuracy of 0.682 ± 0.017.
Random Forest allows deep trees but limits their complexity with
at least 42 observations per leaf, whereas AdaBoost selects
shallower trees and a small learning rate.
The oblique forest selects depth 6 and five projected components,
but does not outperform the ordinary forest.
Tuning reduces both forests' train-validation gaps substantially.

### Oblique Random Forest: interrupted run

The 30-trial nested CV completed, but the subsequent tuning on
all development rows was interrupted before the report was saved.
The nested-CV result above was retained from the terminal output.
Final tuning was then rerun separately with the same settings,
without repeating nested CV. The recovery report contains the
selected hyperparameters, but no nested out-of-fold classification
or fairness reports.

### Feature engineering

Three features were added in src/preprocessing.py:

| Feature | Formula | Purpose |
|---|---|---|
| priors_per_adult_year | priors_count / max(age - 17, 1) | Course example: prior count relative to years since age 17 |
| log_priors_count | log(1 + priors_count) | Reduce the influence of differences at high prior counts |
| age_x_priors | age * priors_count | Provide an explicit age-by-priors interaction |

These formulas do not estimate statistics or use the target.
They are applied after cleaning and de-duplication, before the
development/test split. Missing values remain missing until
imputation inside the pipeline.

Each model was retuned with and without the three features,
using 30 trials and the same inner and outer folds.

| Model | Without engineered features: nested CV | With engineered features: nested CV | Change in mean accuracy |
|---|---|---|---|
| Random Forest | 0.681 ± 0.015 | 0.676 ± 0.009 | -0.005 |
| AdaBoost | 0.682 ± 0.017 | 0.676 ± 0.013 | -0.006 |
| Logistic regression | 0.673 ± 0.016 | 0.676 ± 0.010 | +0.003 |

The feature bundle slightly improves logistic regression's mean
accuracy, while both ensembles score slightly lower.
None of the changes exceeds the corresponding fold standard
deviation. This descriptive comparison does not establish
statistical significance.
The features were tested together, so the experiment cannot
identify each feature's individual contribution.
I would retain the original feature set for the provisional
AdaBoost model.

### Results files

Without engineered features:
- Random Forest: results/run_20261107_211617.txt
- AdaBoost: results/run_20261107_222632.txt
- Logistic regression: results/run_20261107_235855.txt
- Oblique Random Forest, final-tuning recovery:
  results/run_20261107_210732.txt
- Oblique Random Forest default CV: results/run_20261106_173118.txt
  (this earlier report used only 5 tuning trials; its tuned results
  are not used in the 30-trial comparison above)

With all three engineered features:
- Random Forest: results/run_20261107_232122.txt
- AdaBoost: results/run_20261107_230904.txt
- Logistic regression: results/run_20261107_233235.txt

## Week 7: Multiple metrics and model comparison

All models used the same 5,771 development rows and five stratified
outer folds (random_state=42). The original feature set was used.
Preprocessing was fitted within each training fold. The 1,443 test
rows remained locked and were not evaluated.

Each learned model was tuned with 30 Optuna trials per study and
five inner folds. The dummy model was evaluated without tuning.
The table excludes the preliminary 5-trial test run.

### Selection metric

I selected ROC-AUC because it evaluates how well the model ranks
positive cases above negative cases across decision thresholds.
This separates model selection from the choice of a classification
threshold. Precision, recall, F1, F2, balanced accuracy, accuracy and
average precision were also reported to show other aspects of
performance.

### Scoreboard

| Model | Untuned CV ROC-AUC | Tuned nested-CV ROC-AUC, mean ± std | Dummy floor |
|---|---|---|---|
| Dummy | 0.500 | Not tuned | 0.500 |
| Logistic regression | 0.719 | 0.718 ± 0.014 | 0.500 |
| Gaussian Naive Bayes | 0.685 | 0.691 ± 0.012 | 0.500 |
| Decision tree | 0.604 | 0.717 ± 0.017 | 0.500 |
| Random Forest | 0.683 | 0.726 ± 0.013 | 0.500 |
| Oblique Random Forest | 0.685 | 0.726 ± 0.015 | 0.500 |
| AdaBoost | 0.723 | 0.726 ± 0.016 | 0.500 |
| Gradient Boosting | 0.727 | 0.727 ± 0.014 | 0.500 |
| HistGradientBoosting | 0.717 | 0.727 ± 0.016 | 0.500 |

Untuned means the parameters specified for each model in
run_week7.py. Logistic regression, decision tree, Random Forest
and HistGradientBoosting used class_weight="balanced".

### Interpretation

Gradient Boosting had the highest unrounded mean ROC-AUC, although
it ties with HistGradientBoosting at three decimal places.
The leading five ensembles differ by approximately 0.001 at the
reported precision. These differences are small relative to their
fold standard deviations; this comparison does not establish a
statistically significant winner.

Tuning improved the decision tree and both forests substantially.
Logistic regression did not improve, showing that tuning does not
guarantee better outer-fold performance.

I would provisionally select Gradient Boosting and report its
nested-CV ROC-AUC of 0.727 ± 0.014, rather than its best-trial tuning
score. ROC-AUC does not establish calibration or fairness: the
threshold-based classification reports and false-positive rates
by race must be considered separately.

### Reproducibility

run_week7.py executes all nine models sequentially without
modifying config.yaml. Each completed run saves a full text report
and a scoreboard row in results/runs.csv. Nested-CV checkpoints
are saved before final tuning.

Final Gradient Boosting report:
results/run_20261126_014112.txt

Final HistGradientBoosting report:
results/run_20261126_015309.txt
## Week 8 – Does XGBoost need all ten features?

| XGBoost configuration | Features in final model | Mean outer-fold ROC-AUC ± SD |
|---|---:|---:|
| With vote-based feature selection | 2 | 0.725 ± 0.013 |
| With all features | 10 | 0.728 ± 0.014 |

Both configurations used the same five outer folds and 30 Optuna trials per study, with feature selection fitted inside the pipeline. The final selector retained age and priors_count with min_votes = 1. The two-feature configuration scored higher on one of five folds and had a mean paired ROC-AUC difference of −0.0027 (selected minus all features). The corrected paired t-test gave t(4) = −1.008 and p = 0.371 (two-sided). The smaller model achieved similar observed ROC-AUC with eight fewer features, although these five folds do not establish equivalence.
