# Weqaya (وقاية) - Multi-disease risk prediction app

A Streamlit web app with three health-risk calculators: cardiovascular, diabetes, and stroke. Each page takes a short clinical form, runs a scikit-learn model, and shows a risk estimate with a probability.

> **This is an educational prototype, not a medical device.** It is built on public datasets to demonstrate an end-to-end ML pipeline: data cleaning, class-imbalance handling, model training, model persistence and a deployed interface. It is not validated for clinical use and must not be used to make health decisions.

Built as the final project of the **DEPI (Digital Egypt Pioneers Initiative) AI program**.

## What it does

| Page | Inputs | Output |
|---|---|---|
| Home | none | Project intro, bilingual (English / Arabic) |
| Cardiovascular risk | 13 clinical inputs: age, sex, chest pain type, resting BP, cholesterol, fasting blood sugar, resting ECG, max heart rate, exercise angina, ST depression, ST slope, vessels, thalassemia scan | Risk class + probability |
| Diabetes risk | 8 inputs: gender, age, hypertension, heart disease, smoking history, BMI, HbA1c, blood glucose | Risk class + probability |
| Stroke risk | 8 inputs: sex, age, hypertension, heart disease, ever married, average glucose, BMI, smoking status | Risk class + probability |

## My role

Team project. My contribution: the data cleaning and EDA, the model comparison and tuning in `Hyper_Model.ipynb`, model persistence, and the Streamlit application with all three prediction pages wired together.

## Stack

Python - Streamlit - scikit-learn - pandas - NumPy - imbalanced-learn (SMOTE, RandomOverSampler) - Plotly - seaborn - matplotlib - joblib

## Quickstart

```bash
git clone https://github.com/emvsworld9/project.git
cd project
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501.

Python 3.11 is what the devcontainer uses. First load of the Diabetes page takes a few seconds: it refits a Random Forest on 100,000 rows at page load (see *Known rough edges*).

## Project layout

Only four of the page scripts are actually used. `app.py` picks the page from a sidebar radio button and executes the matching file.

| File | Status | Purpose |
|---|---|---|
| `app.py` | **entry point** | Page config, sidebar navigation, dispatches to the four scripts below |
| `home_page_1.py` | used | Home page with the animated intro |
| `first.py` | used | Cardiovascular risk page (loads `models/model.pkl` + `models/scaler.pkl`) |
| `second.py` | used | Diabetes risk page (fits its model at page load) |
| `third.py` | used | Stroke risk page (fits its model at page load) |
| `models/model.pkl`, `models/scaler.pkl` | used | Random Forest + StandardScaler for the cardiovascular page (scikit-learn 1.4.2, 13 features in training order) |
| `Hyper_Model.ipynb` | used (research) | EDA, outlier handling, five-model comparison and grid search on the cardiovascular dataset |
| `home_page.py` | unused | Earlier version of the home page |
| `pages/1_stroke.py`, `pages/2_hypertension.py`, `pages/3_diabetes.py` | unused | Copies of `third.py`, `first.py`, `second.py` (one label differs) |
| `data/diabetes(253k,22).csv` | unused | CDC BRFSS diabetes dataset, 253,680 rows, explored but not wired to a page |
| `data/stroke_data(40k,11).csv` | unused | Raw stroke data, before cleaning |
| `WiQaya_Logo.jpg` | used | Logo on the home page |
| `weqaya.jpg`, `AI_1.jpg` | unused | Logo variant, and a third-party stock image (see *Before publishing*) |

The `pages/` folder does not create Streamlit's built-in multipage navigation here, because `app.py` handles navigation itself with a radio button. Those three files are dead weight and can be deleted without changing behaviour.

## Architecture

```
app.py  (sidebar radio -> exec(file))
  home_page_1.py
  first.py   ->  data/hypertension(26k,14).csv  +  models/scaler.pkl  +  models/model.pkl
  second.py  ->  diabetes_prediction_dataset.csv  ->  SMOTE + oversample  ->  RandomForest (fitted at load)
  third.py   ->  data/df_cleaned_stroke.csv  ->  RandomForest(100) (fitted at load)
```

## Data and models

| Page | Dataset | Rows | Features | Model |
|---|---|---|---|---|
| Cardiovascular | `data/hypertension(26k,14).csv` | 26,083 | 13 clinical features (Cleveland heart-disease schema: `age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal`) | Random Forest, persisted with joblib; `StandardScaler` applied to the 13 inputs |
| Diabetes | `diabetes_prediction_dataset.csv` | 100,000 | 8 (`gender, age, hypertension, heart_disease, smoking_history, bmi, HbA1c_level, blood_glucose_level`) | Random Forest fitted at page load, after SMOTE (ratio 0.12) then RandomOverSampler (0.5) |
| Stroke | `data/df_cleaned_stroke.csv` | 44,006 | 8 (after dropping `work_type` and `Residence_type`) | Random Forest, 100 trees, fitted at page load |

Preprocessing in `Hyper_Model.ipynb`: missing `sex` values filled with the mode (25 rows), IQR outlier clipping on `trestbps`, `chol`, `thalach` and `oldpeak`, then `StandardScaler`, then an 80/20 train/test split with `random_state=42`.

## Evaluation, honestly

Results on the cardiovascular dataset (from `Hyper_Model.ipynb`, 20% hold-out, 4,890 test rows):

| Model | Test accuracy |
|---|---|
| Logistic Regression | 0.868 |
| SVM (RBF) | 0.988 |
| KNN (k=5, also the grid-search winner) | 1.000 |
| Neural net (MLP 100-50) | 1.000 |
| Random Forest (200 trees) | 1.000 |

**These perfect scores are a red flag, not a win.** KNN with k=5 and a plain MLP both reaching 100% on a 13-feature clinical table means the rows are not independent samples: the file is almost certainly a large synthetic or oversampled expansion of the 303-row Cleveland heart-disease dataset (26,083 rows, zero exact duplicates, yet perfectly separable). The 86.8% logistic regression score is the only number in that table I would quote as a realistic baseline.

### The stroke page

The stroke dataset is a **44,006-row synthetic rebuild**, not the original data: 46.3% of its rows are labelled stroke (23,627 negative, 20,379 positive) and it contains no duplicate rows. The public Kaggle stroke dataset it is derived from has 5,110 rows at about 4.9% positive. A Random Forest on a held-out 20% split scores accuracy 0.989, precision 0.977, recall 1.000 and ROC-AUC 0.9998, and it flags 47% of cases as positive.

That is a score of the dataset, not of clinical skill. Perfectly separable labels mean the synthetic file encodes the answer, so the 99% figure says nothing about how the model would behave on real patients. I tried the standard imbalance remedies and they changed nothing: class weighting gave accuracy 0.988 and recall 0.9995, and tuning the threshold on a validation split picked 0.0, which labels every patient positive. The shipped model is therefore the plain Random Forest at 0.5, and the app shows its estimated probability instead of hiding it. It is a teaching prototype.

The diabetes page still reports no score: it refits on the full dataset at page load with resampling applied before the split, which inflates any metric you could compute from it.

What the project does show, and what a reviewer should read it as: a working multi-page app, three separate data pipelines, class-imbalance handling, model persistence, and a model comparison study that is honest about its own leakage.

## Known rough edges

- **The page is called "Cardiovascular risk" now, but its data is still heart-disease data.** The features (chest pain type, ST depression, fluoroscopy vessels, thalassemia scan) are cardiology-diagnosis variables, and the notebook's own target axis is labelled "Heart Diseases Status". The label matches the data; the file name `first.py` and the dataset file `data/hypertension(26k,14).csv` were left alone so nothing else broke. Renaming those two is the tidy next step.
- **Two pages train at load time.** `second.py` and `third.py` fit a Random Forest every time the page opens, which is slow and makes the app's behaviour depend on the random seed. Saving those models the way `first.py` does would make the app faster and the results reproducible.
- **The navigation uses `exec(open(...).read())`.** It works, but it hides the page structure from Streamlit and from linters. `st.Page` / `st.navigation` (Streamlit 1.36+) or a plain `import` of a `render()` function is the cleaner pattern.
- **Remote images are hotlinked** from Bing, Mehr News, Cleveland Clinic and a horoscope site inside `first.py` and `third.py`. They can disappear or be unlicensed. Local assets are safer.
- **No tests, no pinned versions.** `requirements.txt` is unpinned, so a fresh install today may behave differently from the environment the app was built in.

## Before publishing

- `AI_1.jpg` is a third-party stock graphic carrying another company's logo (NeoLogic). It is not used by the app. Remove it from the repo rather than ship someone else's branding.
- Add 2-3 screenshots of the running app (Home, Diabetes result, Stroke result) and reference them at the top of this README. Screenshots are the fastest thing a reviewer can check.
- Consider renaming the repository from `project` to `weqaya` and filling in the repo description: "Streamlit app that estimates cardiovascular, diabetes and stroke risk from clinical inputs (scikit-learn)."

## Author

Ayman Ashraf - mechatronics engineer, machine learning. Tanta, Egypt.
