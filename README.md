# Air Quality Category Prediction from Bus Sensors

This project predicts the air quality category (Good, Satisfactory, Moderate, Poor or Very Poor) from low-cost sensors fitted on 4 college buses. I trained 8 models, picked the best one and made a FastAPI app for it.

**Final model:** Random Forest, 99.1% accuracy on days it had never seen.

## Setup

I used Python 3.10.

```bash
git clone https://github.com/syedazif321/AirIot.git
cd AirIot
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Run the app

The trained models are in the repo, so the app runs without training.

```bash
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/docs, or use curl:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"raw_pm25": 50.9, "raw_pm10": 141.2, "temperature": 25.23, "humidity": 45.76, "speed": 34.74, "latitude": 17.38234, "longitude": 78.558126, "hour": 7, "bus": "6S", "month": 2}'
```

```json
{"category": "Moderate", "confidence": 1.0}
```

Buses are `1B`, `1M`, `5L` and `6S`, and months are 1 to 7. Wrong input gives a 422 error with the reason.

Run the tests with `python -m pytest`. If ROS is installed, use `PYTHONPATH= python -m pytest`.

## Train the models

Run the notebooks in this order:

1. [01_dataset_understanding.ipynb](notebooks/01_dataset_understanding.ipynb): the data and the target
2. [02_eda_preprocessing.ipynb](notebooks/02_eda_preprocessing.ipynb): charts, cleaning and split. It creates the `data/` folder.
3. [03_model_training.ipynb](notebooks/03_model_training.ipynb): trains the 8 models
4. [04_model_evaluation.ipynb](notebooks/04_model_evaluation.ipynb): tuning and test results

Or run the same training with scripts:

```bash
python -m src.preprocess
python -m src.train
python -m src.tune
python -m src.evaluate
```

The random seed is 42. Only the sample used to check training accuracy uses seed 1.

## Dataset

- **Source:** [AirIoT GPS-Based Air Pollution Dataset](https://www.india-data.org/datasets/337b9a10-192e-4327-ae2f-abd9f3c979eb) from India-Data (SCRC, IIIT Hyderabad)
- **File used:** `Dataset/All_Buses_Combined_Dataset/All_Buses_FinalData.csv`. The other files in `Dataset/` have the same rows, split by bus and by time of day.
- **Size:** 324,709 rows, 14 columns, 150 days (January to July 2024)

The category is made from calibrated PM2.5 using the [CPCB ranges](https://ies.gov.in/arthapedia/concept/national-air-quality-index), so this is a classification problem.

| Category | Calibrated PM2.5 (µg/m³) | Rows |
|---|---|---|
| Good | up to 30 | 25.7% |
| Satisfactory | above 30 to 60 | 42.6% |
| Moderate | above 60 to 90 | 20.7% |
| Poor | above 90 to 120 | 7.9% |
| Very Poor | above 120 | 3.1% |

## EDA and preprocessing

- There are no missing values or duplicates. January has the worst air.
- I removed 557 rows (0.2%) with impossible temperature (below 5°C or above 60°C) or speed (above 100 km/h).
- The data is split by whole days, because readings are only seconds apart: 222,345 train, 50,674 validation and 51,133 test rows.
- **Inputs:** raw PM2.5, raw PM10, temperature, humidity, speed, latitude, longitude, hour, bus and month.
- Calibrated PM2.5 and PM10 are not used, because the category is made from calibrated values.
- Numbers are scaled with `StandardScaler`. Bus and month are one-hot encoded. Both are fitted on training data only.

## Models and results

Other settings are the scikit-learn defaults. SVM and KNN are slow, so they use 30,000 training rows. Precision, recall, F1 and ROC-AUC are averaged over the 5 categories.

| Model | Settings | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|---|
| **Final model** (tuned Random Forest) | `n_estimators=100, max_features=None, min_samples_leaf=1` | 0.991 | 0.986 | 0.989 | 0.987 | 0.995 |
| Decision Tree | `min_samples_leaf=5` | 0.991 | 0.982 | 0.986 | 0.984 | 0.993 |
| Neural Network | `hidden_layer_sizes=(64, 32), batch_size=500, max_iter=50` | 0.986 | 0.981 | 0.983 | 0.982 | 0.999 |
| Gradient Boosting | `max_iter=100, learning_rate=0.1` | 0.986 | 0.975 | 0.976 | 0.975 | 0.998 |
| Random Forest | `n_estimators=100, min_samples_leaf=5` | 0.983 | 0.976 | 0.957 | 0.966 | 0.999 |
| SVM | `C=10, kernel="rbf", gamma="scale"` | 0.967 | 0.953 | 0.953 | 0.953 | 0.994 |
| Logistic Regression | `C=1.0, max_iter=1000` | 0.932 | 0.897 | 0.904 | 0.900 | 0.995 |
| KNN | `n_neighbors=5` | 0.802 | 0.811 | 0.760 | 0.783 | 0.939 |
| Naive Bayes | defaults | 0.703 | 0.686 | 0.704 | 0.685 | 0.926 |

**Tuning:** 3-fold cross-validation on the training days, with all rows of one day in the same fold.

| Model | Values tried | Best | F1 |
|---|---|---|---|
| Decision Tree | `max_depth` 10, None; `min_samples_leaf` 1, 5, 20 | None, 1 | 0.9950 |
| Random Forest | `max_features` sqrt, None; `min_samples_leaf` 1, 5 | None, 1 | 0.9952 |

Random Forest was slightly better, so I chose it before looking at the test results.

## Limitations

- The score is high because the category is almost a formula of raw PM2.5, bus and month. The model mainly learns the sensor correction, and the other inputs add very little.

- It is not the official AQI, which uses 24-hour averages and several pollutants.
