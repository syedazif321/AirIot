# Category Prediction from Bus Sensors

This project predicts the air quality category (Good, Satisfactory, Moderate, Poor or Very Poor) from a low-cost PM2.5 sensor fitted on college buses. I trained 8 models, picked the best one and made a FastAPI app for it.

**Final model:** Random Forest, 99.2% accuracy on days it had never seen.

**Note:** the score is high because the category is almost a formula of the raw reading, the bus and the month. A simple formula gives about the same score (99.1%).

## Setup

I used Python 3.10. The same environment runs the notebooks, scripts, tests and app.

```bash
git clone https://github.com/syedazif321/AirIot.git
cd AirIot

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The trained models are already in the repo, so the app runs without training.

| Packages | Used for |
|---|---|
| pandas, numpy | Data handling |
| matplotlib, seaborn | Charts |
| scikit-learn, joblib | Models, and saving them |
| jupyter, ipykernel, nbconvert, nbformat | Notebooks |
| fastapi, uvicorn | API |
| pytest, httpx | Tests |

Exact versions are in [requirements.txt](requirements.txt).

## Run the app

```bash
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs to try it in the browser, or use curl:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"raw_pm25": 64.6, "bus": "1B", "month": 1}'
```

```json
{"category": "Moderate", "confidence": 1.0}
```

| Input | Allowed values |
|---|---|
| `raw_pm25` | 0 to 500 |
| `bus` | `1B`, `1M`, `5L`, `6S` |
| `month` | 1 to 7 (the data covers January to July) |

Wrong input gives a 422 error with the reason.

Run the tests with:

```bash
python -m pytest
```


## Train the models again

**With the notebooks:** choose the `.venv` kernel and run them in this order. Notebook 2 creates the `data/` folder, so run it before 3 and 4.

1. [01_dataset_understanding.ipynb](notebooks/01_dataset_understanding.ipynb): the data and the target
2. [02_eda_preprocessing.ipynb](notebooks/02_eda_preprocessing.ipynb): charts, cleaning, split, choosing inputs
3. [03_model_training.ipynb](notebooks/03_model_training.ipynb): trains the 8 models
4. [04_model_evaluation.ipynb](notebooks/04_model_evaluation.ipynb): tuning, test results, final model

**With the scripts:** same training, without the charts. Run them from the project folder. They skip the temperature and humidity cleaning because the final model does not use those columns.

```bash
python -m src.preprocess
python -m src.train
python -m src.tune
python -m src.evaluate
```

The random seed is 42. Only the sample used to check training accuracy uses seed 1.

## Dataset

- **Name:** AirIoT GPS-Based Air Pollution Dataset, 
- **Source:** [India-Data](https://www.india-data.org/datasets/337b9a10-192e-4327-ae2f-abd9f3c979eb)
- **File used:** `Dataset/All_Buses_Combined_Dataset/All_Buses_FinalData.csv`
- **Size:** 324,709 rows, 14 columns, 4 college buses, 150 days (3 January to 8 July 2024)
- **Columns:** date, time, raw and calibrated PM2.5 and PM10, temperature, humidity, latitude, longitude, speed, bus, morning/evening and route

**Target:** the dataset has no category column. It is made from calibrated PM2.5 using the [CPCB ranges](https://ies.gov.in/arthapedia/concept/national-air-quality-index), so this is a classification problem.

| Category | Calibrated PM2.5 (µg/m³) | Share of rows |
|---|---|---|
| Good | up to 30 | 25.7% |
| Satisfactory | above 30 to 60 | 42.6% |
| Moderate | above 60 to 90 | 20.7% |
| Poor | above 90 to 120 | 7.9% |
| Very Poor | above 120 | 3.1% |

Very Poor includes the 16 rows above 250 (Severe).

## EDA and preprocessing

- There are no missing values or duplicate rows.
- January has the worst air, and it improves towards July.
- Temperature and humidity are wrong in 555 rows because of a faulty sensor on bus 1M. These values are replaced with the training median. No rows are removed.
- The data is split by **whole days**, not random rows. Readings are seconds apart, so a random split would put almost the same rows in train and test.
- The inputs are **raw PM2.5, bus and month**. Adding the other columns did not improve the validation score.
- Raw PM2.5 is scaled with `StandardScaler`. Bus and month are one-hot encoded. Both are fitted on training data only.
- Calibrated PM2.5 and PM10 are never used as inputs, because the target comes from calibrated PM2.5.

| Split | Rows |
|---|---|
| Train | 222,712 |
| Validation | 50,864 |
| Test | 51,133 |

## Models and settings

Settings not listed are the scikit-learn defaults.

| Model | Settings |
|---|---|
| Logistic Regression | `C=1.0, max_iter=1000` |
| Decision Tree | `min_samples_leaf=5` |
| Random Forest | `n_estimators=100, min_samples_leaf=5` |
| SVM | `C=10, kernel="rbf", gamma="scale"`, 30,000 rows |
| KNN | `n_neighbors=5`, 30,000 rows |
| Naive Bayes | `GaussianNB` defaults |
| Gradient Boosting | `HistGradientBoostingClassifier, max_iter=100, learning_rate=0.1` |
| Neural Network | `hidden_layer_sizes=(64, 32), batch_size=500, max_iter=50` |
| **Final model** | Random Forest, `n_estimators=100, min_samples_leaf=1` |

SVM and KNN are slow on large data, so they use a random sample of the training rows.

### Tuning

I tuned Random Forest and Gradient Boosting with 3-fold cross-validation on the training days. All rows of one day stay in the same fold.

| Model | Values tried | Best values | F1 |
|---|---|---|---|
| Random Forest | `n_estimators` 50, 100; `min_samples_leaf` 1, 5, 20 | 100 and 1 | 0.996 |
| Gradient Boosting | `learning_rate` 0.05, 0.1; `max_iter` 100, 200 | 0.05 and 100 | 0.990 |

Random Forest was better, so it is the final model.

## Results on the test days

Precision, recall, F1 and ROC-AUC are averaged equally over the 5 categories.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Random Forest | 0.992 | 0.987 | 0.990 | 0.989 | 0.998 |
| **Final model (tuned Random Forest)** | **0.992** | **0.987** | **0.990** | **0.988** | **0.995** |
| Decision Tree | 0.990 | 0.983 | 0.988 | 0.985 | 0.995 |
| Neural Network | 0.988 | 0.983 | 0.984 | 0.984 | 0.999 |
| SVM | 0.986 | 0.981 | 0.982 | 0.981 | 0.998 |
| Gradient Boosting | 0.987 | 0.978 | 0.980 | 0.979 | 0.999 |
| KNN | 0.986 | 0.977 | 0.969 | 0.973 | 0.995 |
| Logistic Regression | 0.932 | 0.898 | 0.906 | 0.902 | 0.994 |
| Naive Bayes | 0.700 | 0.706 | 0.704 | 0.692 | 0.919 |

I chose the final model from the tuning scores, before looking at the test results. The normal Random Forest is slightly higher here, but the difference is very small.

Train and test accuracy are close (0.998 and 0.992 for the final model), so there is no clear overfitting. All scores are in [models/test_results.csv](models/test_results.csv).

## Limitations

- The model mainly learns the sensor correction. Without the PM columns, accuracy is only about 51%.
- It only works for these 4 buses and January to July.
- It is not the official AQI, which uses 24-hour averages and several pollutants.
- Most mistakes are in January and April, where the sensor calibration seems to change in the middle of the month.

## Adding new data

1. Add the new rows to the CSV file, with the same columns. They must include calibrated PM2.5, because the category is made from it.
2. Run the four scripts again.
3. For a new bus or month, also update the allowed values in `app/main.py`.

## Project structure

```
├── app/main.py          FastAPI app
├── src/                 preprocess, train, tune and evaluate scripts
├── notebooks/           the 4 notebooks
├── models/              trained models and result tables
├── tests/               API tests
├── Dataset/             original data
└── requirements.txt     dependencies
```
