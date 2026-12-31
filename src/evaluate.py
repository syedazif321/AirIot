# Check all the saved models on the test days
import logging

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

from src.preprocess import FEATURES, LABELS
from src.train import models

if __name__ == "__main__":
    test = pd.read_csv("data/test.csv")

    for name in models:
        pred = joblib.load(f"models/{name}.joblib").predict(test[FEATURES])
        accuracy = accuracy_score(test["Category"], pred)
        f1 = f1_score(test["Category"], pred, average="macro")
        logging.info("%s: accuracy %.4f, F1 %.4f", name, accuracy, f1)

    pred = joblib.load("models/final_model.joblib").predict(test[FEATURES])
    logging.info("\nFinal model:\n%s", classification_report(test["Category"], pred, labels=LABELS, digits=4))
