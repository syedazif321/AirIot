#  Category Prediction from Bus Sensors

This project predicts the PM2.5 category (Good, Satisfactory, Moderate, Poor or Very Poor) from the raw reading of a low-cost air quality sensor. It covers data analysis, preprocessing, training 8 models, evaluation and a FastAPI app.

**Final model:** Random Forest, 99.2% accuracy and 0.988 macro F1 on days it had never seen.

> **Important:** the high score is expected. The target is almost a formula of the raw reading, the bus and the month, and a simple formula scores about the same (99.1%). 

## Setup

The project was tested with Python 3.10. One environment runs everything: notebooks, scripts, tests and the app.

```bash
git clone https://github.com/syedazif321/AirIot.git
cd AirIot

python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

The trained models are included, so you can run the app straight away.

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

Invalid input returns a 422 error that says what is wrong.

Run the tests with:

```bash
python -m pytest
```

If ROS is installed on your computer, use `PYTHONPATH= python -m pytest` instead, because ROS adds its own pytest plugins.

## Train the models again

**With the notebooks:** open them in Jupyter or VS Code, choose the `.venv` kernel and run them in this order. Notebook 2 creates the `data/` folder that notebooks 3 and 4 need.

1. [01_dataset_understanding.ipynb](notebooks/01_dataset_understanding.ipynb): the data and the target
2. [02_eda_preprocessing.ipynb](notebooks/02_eda_preprocessing.ipynb): charts, cleaning, split, choosing inputs
3. [03_model_training.ipynb](notebooks/03_model_training.ipynb): trains the 8 models
4. [04_model_evaluation.ipynb](notebooks/04_model_evaluation.ipynb): tuning, test results, final model

**With the scripts:** these repeat the same training without the charts. They skip the temperature and humidity cleaning, because the final inputs do not use those columns.

```bash
python -m src.preprocess
python -m src.train
python -m src.tune
python -m src.evaluate
```

The random seed is 42 everywhere, except the 20,000-row sample used to measure training accuracy (seed 1).

## Dataset

- **Name:** AirIoT GPS-Based Air Pollution Dataset, SCRC, IIIT Hyderabad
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

The final model was chosen by cross-validation on the training days, before looking at the test results. That is why it stays the final choice even though the untuned version scores slightly higher here.

## Limitations

- **The model mainly learns the sensor calibration.** It does not show that air pollution is easy to predict. Without the PM columns, accuracy drops to about 51%.
- **It only covers these 4 buses and January to July.** A new bus or month needs new data.
- **It is not the official AQI.** The CPCB ranges are for 24-hour averages, and the official AQI uses several pollutants.
- **Most mistakes are in January and April**, where the calibration seems to change in the middle of the month.

## Project structure

```
├── app/main.py          FastAPI app
├── src/                 preprocess, train, tune and evaluate scripts
├── notebooks/           the 4 notebooks
├── models/              trained models and result tables
├── tests/               API tests
├── docs/                technical report
├── Dataset/             original data
└── requirements.txt     dependencies
```
