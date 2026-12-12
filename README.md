# Machine Failure Prediction

Machine Learning semester project, Fall 2026, Department of Computer Science, Sukkur IBA University.

**Team:** Alia Kalwar (023-24-0097, Team Lead) and Shifa (023-24-0095). Both members worked together on every part of the project.
**Instructor:** Dr Zakriya | **Section:** BSCS-5, Section D

**Live demo:** https://machine-failure-prediction-tau.vercel.app/
**Demo recording:** [demo_recording.mp4](demo_recording.mp4) (about 55 seconds)

## What this project does

It predicts whether a machine will fail (1) or not (0) from its product type and five operating readings: air temperature, process temperature, rotational speed, torque and tool wear. A Flask web app lets anyone enter readings and get a live prediction from three models.

## Dataset

AI4I 2020 Predictive Maintenance Dataset, UCI Machine Learning Repository, licence CC BY 4.0.
https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

10,000 rows, 14 columns, no missing values, 339 failures (3.39%). The data is synthetic, so the scores do not prove performance on a real factory.

## Method in short

- **Leakage audit:** UDI, Product ID and the five failure-cause flags (TWF, HDF, PWF, OSF, RNF) are removed, because they would not be known before a failure.
- **Split first:** 80% train (8,000) and 20% test (2,000), stratified, seed 42.
- **Preprocessing inside a Pipeline:** one-hot encoding for type and StandardScaler for numbers, fitted on training folds only.
- **Derived features:** `temp_diff`, `power` and `strain`, calculated from the same row.
- **Models:** majority-class baseline, Logistic Regression, Decision Tree and Random Forest, all with balanced class weights.
- **Tuning:** GridSearchCV with 5-fold stratified cross-validation on the training set, scored by failure-class F1. The test set is used once.

## Results on the 2,000 test machines

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- |
| Majority-class baseline | 0.966 | 0.000 | 0.000 | 0.000 | 0.500 |
| Logistic Regression | 0.858 | 0.179 | 0.882 | 0.298 | 0.939 |
| Decision Tree | 0.960 | 0.455 | 0.897 | 0.604 | 0.945 |
| **Random Forest (selected)** | **0.993** | **0.935** | **0.853** | **0.892** | **0.982** |

The Random Forest was chosen by cross-validated F1 (0.861), not by the test set. With only 68 test failures, a bootstrap 95% interval for its F1 is 0.828 to 0.941. The three derived features raise test F1 from 0.653 to 0.892.

## Web app screenshots

| Home | Predict (typical machine) | Predict (high-stress example) |
| --- | --- | --- |
| ![Home](screenshots/app_home.png) | ![Typical](screenshots/app_predict_typical.png) | ![High stress](screenshots/app_predict_risk.png) |

| Models | Data |
| --- | --- |
| ![Models](screenshots/app_models.png) | ![Data](screenshots/app_data.png) |

## Project files

| File | Purpose |
| --- | --- |
| `train.py` | Loads the data, trains and evaluates the models, saves all results |
| `notebook.ipynb` | The same steps as documented cells, already run, plus the extra analysis used in the report |
| `features.py` | The three derived features, shared by training and the website |
| `app.py` | Flask website with the `/api/predict` endpoint |
| `templates/` | HTML pages: Home, Predict, Models, Data |
| `model.joblib`, `metrics.json` | Saved models and metrics used by the website |
| `results_table.csv`, `error_analysis.csv` | Test results and the 14 wrong predictions |
| `eda/`, `report_figures/` | Plots used in the report |
| `screenshots/` | Screenshots of the web app |
| `requirements.txt` | Pinned package versions |

## How to run

1. Install the packages: `pip install -r requirements.txt` (the notebook and training script also need `matplotlib`).
2. Dataset: `train.py` downloads it from UCI if `data/ai4i2020.csv` is missing. You can also place the CSV there yourself.
3. Train (optional, the saved model is included): `python train.py`. This writes `model.joblib`, `metrics.json`, `results_table.csv`, `error_analysis.csv` and the plots in `eda/`.
4. Start the website: `python app.py`, then open http://127.0.0.1:5000

The seed is 42 everywhere, so results repeat on every run.

## Deploy

Push the project to GitHub (with `model.joblib`, `metrics.json` and `eda/`, but not `data/`) and import the repository in Vercel.

## Limitations

- The data is synthetic and the derived features follow the failure causes named in the dataset description, so real-world gains may be smaller.
- The test set has only 68 failures, so one error changes recall by 1.47 points.
- Model scores are risk indicators, not calibrated probabilities.

## AI use disclosure

- **Tools:** Claude (Anthropic) and ChatGPT (OpenAI).
- **Used for:** debugging, explaining technical points, rewriting the report text, preparing slides and checking report numbers against the program output.
- **Share:** roughly 25% of the effort was AI-assisted, mostly wording, layout and debugging.
- **What we checked ourselves:** we ran `train.py` and the notebook and compared every number in the report with `results_table.csv`, `metrics.json` and `error_analysis.csv`. We reviewed the error analysis so we can explain it.

## Reference

Matzka, S. (2020). AI4I 2020 Predictive Maintenance Dataset. UCI Machine Learning Repository.
