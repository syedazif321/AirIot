"""Train the 8 models and compare them on the validation days."""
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

from src.preprocess import DATA_DIR, FEATURES, MODEL_DIR, SEED, TARGET, build_preprocessor, logger

MODELS = {
    "logistic_regression": LogisticRegression(C=1.0, max_iter=1000),
    "decision_tree": DecisionTreeClassifier(min_samples_leaf=5, random_state=SEED),
    "random_forest": RandomForestClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=-1, random_state=SEED),
    "svm": SVC(C=10, kernel="rbf", gamma="scale", random_state=SEED),
    "knn": KNeighborsClassifier(n_neighbors=5),
    "naive_bayes": GaussianNB(),
    "gradient_boosting": HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, random_state=SEED),
    "neural_network": MLPClassifier(hidden_layer_sizes=(64, 32), batch_size=500, max_iter=50, random_state=SEED),
}
SLOW_MODELS = ["svm", "knn"]  # trained on 30,000 rows


def main():
    train = pd.read_csv(DATA_DIR / "train.csv")
    val = pd.read_csv(DATA_DIR / "val.csv")
    sample = train.sample(30000, random_state=SEED)

    for name, model in MODELS.items():
        data = sample if name in SLOW_MODELS else train
        pipe = make_pipeline(build_preprocessor(), model)
        pipe.fit(data[FEATURES], data[TARGET])

        pred = pipe.predict(val[FEATURES])
        logger.info("%-20s accuracy %.4f  F1 %.4f", name, accuracy_score(val[TARGET], pred),
                    f1_score(val[TARGET], pred, average="macro"))
        joblib.dump(pipe, MODEL_DIR / f"{name}.joblib", compress=3)


if __name__ == "__main__":
    main()
