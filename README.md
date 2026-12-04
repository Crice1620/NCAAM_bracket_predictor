# NCAA March Madness Tournament Selection & Seeding Predictor

## Overview

This project builds a machine-learning pipeline to predict the **68-team NCAA Division I men's basketball tournament field**, distinguish automatic qualifiers from at-large selections, and assign seeds 1–16.

The pipeline combines historical tournament results with team-level ratings from **Bart Torvik**. It trains separate Random Forest models for automatic bids and at-large bids, then trains a regression model to estimate tournament seeds. A chronological validation process evaluates the models on past seasons before the final models generate the target-season field.

The full implementation is in [`Model.py`](Model.py).

## How it works

1. **Historical data collection.** For each training season, the pipeline downloads Bart Torvik's archived daily team-results data and selects the snapshot immediately after Selection Sunday.
2. **Tournament labels.** Tournament teams and seeds are collected from the season's NCAA tournament Wikipedia page. The pipeline matches team names between the two sources using normalized names and fuzzy matching, and writes a name-matching audit for each season.
3. **Conference features.** Each team receives conference-relative features, including differences from conference averages and indicators for leading its conference in Barthag or WAB.
4. **Automatic-bid model.** A Random Forest classifier estimates each team's probability of receiving an automatic bid.
5. **At-large model.** A second Random Forest classifier estimates at-large qualification probability among teams that were not automatic qualifiers.
6. **Field construction.** The model selects one automatic-bid candidate per conference (up to 32), then fills the remaining places using at-large probabilities until the field reaches 68 teams.
7. **Seeding model.** A Random Forest regressor estimates seed scores for the selected teams. The 68 teams are ranked and assigned the standard four-team seed-line distribution.
8. **Chronological validation.** Models are evaluated by training on seasons before each validation year and predicting that later season.

## Model inputs

The current feature set is defined in `Model.py`.

| Feature group | Variables |
|---|---|
| Team ratings | Bart Torvik rank, Barthag, adjusted offense, adjusted defense, adjusted offense rank, adjusted defense rank, WAB, WAB rank, current rank |
| Conference context | Conference Barthag difference, conference rank difference, conference WAB difference, conference-leading Barthag indicator, conference-leading WAB indicator |

## Training and prediction seasons

The script currently uses the following historical seasons:

- **Training seasons:** 2015–2019 and 2021–2025
- **Target season:** 2026
- **2020:** Excluded from the training set

Selection Sunday dates for the historical and target seasons are defined in `SELECTION_SUNDAY` in `Model.py`.

## Outputs

When the script completes, it writes files to `~/Documents/march_madness_predictor/outputs/`.

| Output | Description |
|---|---|
| `predicted_2026_field.csv` | Predicted 68-team field, selection type, probabilities, predicted seed, and model features |
| `chronological_validation.csv` | Season-by-season validation metrics |
| `feature_importance.csv` | Feature importance from the automatic-bid, at-large, and seeding models |
| `all_team_seasons.csv` | Combined team-season modeling dataset |
| `name_match_audit_<year>.csv` | Team-name matching audit for each season |
| `auto_bid_model.joblib` | Trained automatic-bid classifier |
| `at_large_model.joblib` | Trained at-large classifier |
| `seeding_model.joblib` | Trained seeding regressor |

Raw Torvik snapshots, tournament labels, and assembled season datasets are cached in a `cache/` directory under the project working directory to reduce repeat downloads.

## Running the project

### Requirements

- Python 3.10 or newer recommended
- Internet connection for downloading Bart Torvik archives and tournament seed pages

Install the dependencies:

```bash
pip install -r requirements.txt
```

Run the full pipeline from the repository directory:

```bash
python Model.py
```

The script also checks/installs its required Python packages when it starts.

## Validation metrics

The chronological validation reports:

- Selection accuracy
- Precision
- Recall
- F1 score
- ROC AUC for tournament selection
- ROC AUC for at-large selection
- Automatic-bid hit rate
- Seed mean absolute error (MAE)

The validation is chronological: for each validation season, only earlier seasons are used for training.

## Data sources

- [Bart Torvik](https://barttorvik.com/) — archived team ratings and results
- [Wikipedia NCAA Division I men's basketball tournament pages](https://en.wikipedia.org/wiki/NCAA_Division_I_men%27s_basketball_tournament) — historical tournament teams and seeds

## Notes and limitations

- The project relies on the structure and availability of Bart Torvik's archived ZIP files and Wikipedia tables. Changes to either source may require updates to the data-collection functions.
- Team-name matching uses a normalized exact match first and fuzzy matching second. Review each `name_match_audit_<year>.csv` file and any unmatched-team warnings.
- The model uses one snapshot per season, taken immediately after Selection Sunday according to the dates configured in the script.
- The field-construction step is a modeling approximation: it chooses the highest automatic-bid probability team in each conference and then fills remaining spots by at-large probability. It does not reproduce the NCAA selection committee's full deliberation process.
- Predicted probabilities are model scores and should not automatically be interpreted as perfectly calibrated real-world probabilities.
- The current code is configured for the 2026 target season. Update `TARGET_SEASON`, `SELECTION_SUNDAY`, and the training-season list before using it for another tournament year.

## Repository contents

| File | Description |
|---|---|
| `Model.py` | Complete data collection, feature engineering, validation, model training, and prediction pipeline |
| `Model.qmd` | Quarto project overview and run guide |
| `readme.qmd` | Quarto source for this README |
| `README.md` | GitHub landing-page documentation |
| `requirements.txt` | Python dependencies |
| `.gitignore` | Excludes local caches, outputs, and generated model artifacts |

## Reproducibility

The script uses fixed `random_state=42` values for its Random Forest models. External data sources can change, so reproducibility is best supported by retaining the downloaded cache files used for a particular run and documenting the run date.
