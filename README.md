# Machine Failure Prediction

Semester project for Machine Learning, Fall 2026.
Dataset: AI4I 2020 Predictive Maintenance, UCI Machine Learning Repository,
https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset (CC BY 4.0)

## Files

| File | Purpose |
| --- | --- |
| train.py | loads data, trains and evaluates the models, saves the results |
| notebook.ipynb | the same steps as notebook cells (for the code submission) |
| features.py | the three extra features, shared by training and website |
| app.py | Flask website |
| templates/ | HTML pages |
| requirements.txt | packages used by the website |

## Run

1. Put `ai4i2020.csv` inside the `data` folder (train.py downloads it from UCI if it is missing).
2. `python train.py` creates `model.joblib`, `metrics.json`, `results_table.csv`,
   `error_analysis.csv` and the plots in `eda/`.
3. `python app.py` and open http://127.0.0.1:5000

The same seed (42) is used everywhere, so results repeat on every run.

## Deploy

Push the project to GitHub (including `model.joblib`, `metrics.json` and `eda/`, but not `data/`)
and import the repository in Vercel.

## AI use disclosure (fill in before submitting the report)

Tool used:
What it was used for:
Approximate share of the work:
What we checked or changed ourselves:
