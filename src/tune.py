"""Tune the tree ensemble models and save the best one as the final model."""
import joblib
import pandas as pd
from sklearn.model_selection import GridSearchCV, GroupKFold

from src.preprocess import DATA_DIR, FEATURES, MODEL_DIR, TARGET, logger

GRIDS = {
    "random_forest": {
        "randomforestclassifier__n_estimators": [50, 100],
        "randomforestclassifier__min_samples_leaf": [1, 5, 20],
    },
    "gradient_boosting": {
        "histgradientboostingclassifier__learning_rate": [0.05, 0.1],
        "histgradientboostingclassifier__max_iter": [100, 200],
    },
}


def main():
    train = pd.read_csv(DATA_DIR / "train.csv")

    searches = []
    for name, grid in GRIDS.items():
        model = joblib.load(MODEL_DIR / f"{name}.joblib")
        search = GridSearchCV(model, grid, scoring="f1_macro", cv=GroupKFold(n_splits=3))
        search.fit(train[FEATURES], train[TARGET], groups=train["Date"])
        logger.info("%s: CV F1 %.4f %s", name, search.best_score_, search.best_params_)
        searches.append(search)

    best = max(searches, key=lambda s: s.best_score_)
    joblib.dump(best.best_estimator_, MODEL_DIR / "final_model.joblib", compress=3)


if __name__ == "__main__":
    main()
