# Tune Random Forest and Gradient Boosting, and save the better one
import logging

import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, GroupKFold

from src.preprocess import FEATURES

settings = {
    "random_forest": {
        "randomforestclassifier__n_estimators": [50, 100],
        "randomforestclassifier__min_samples_leaf": [1, 5, 20],
    },
    "gradient_boosting": {
        "histgradientboostingclassifier__learning_rate": [0.05, 0.1],
        "histgradientboostingclassifier__max_iter": [100, 200],
    },
}

if __name__ == "__main__":
    train = pd.read_csv("data/train.csv")
    best_score = 0

    for name in settings:
        model = joblib.load(f"models/{name}.joblib")
        # GroupKFold keeps all rows of one day in the same fold
        search = GridSearchCV(model, settings[name], scoring="f1_macro", cv=GroupKFold(n_splits=3))
        search.fit(train[FEATURES], train["Category"], groups=train["Date"])
        logging.info("%s: F1 %.4f, best settings %s", name, search.best_score_, search.best_params_)

        if search.best_score_ > best_score:
            best_score = search.best_score_
            best_model = search.best_estimator_

    joblib.dump(best_model, "models/final_model.joblib", compress=3)
