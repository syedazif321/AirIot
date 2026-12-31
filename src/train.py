# Train the 8 models and check them on the validation days
import logging
import os

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.preprocess import FEATURES, make_preprocessor

models = {
    "logistic_regression": LogisticRegression(C=1.0, max_iter=1000),
    "decision_tree": DecisionTreeClassifier(min_samples_leaf=5, random_state=42),
    "random_forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=42),
    "svm": SVC(C=10, kernel="rbf", gamma="scale", random_state=42),
    "knn": KNeighborsClassifier(n_neighbors=5),
    "naive_bayes": GaussianNB(),
    "gradient_boosting": HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, random_state=42),
    "neural_network": MLPClassifier(hidden_layer_sizes=(64, 32), batch_size=500, max_iter=50, random_state=42),
}

if __name__ == "__main__":
    os.makedirs("models", exist_ok=True)
    train = pd.read_csv("data/train.csv")
    val = pd.read_csv("data/val.csv")
    sample = train.sample(30000, random_state=42)

    for name, model in models.items():
        # SVM and KNN are slow, so they use fewer rows
        data = sample if name in ["svm", "knn"] else train

        pipe = make_pipeline(make_preprocessor(), model)
        pipe.fit(data[FEATURES], data["Category"])
        joblib.dump(pipe, f"models/{name}.joblib", compress=3)

        pred = pipe.predict(val[FEATURES])
        accuracy = accuracy_score(val["Category"], pred)
        f1 = f1_score(val["Category"], pred, average="macro")
        logging.info("%s: accuracy %.4f, F1 %.4f", name, accuracy, f1)
