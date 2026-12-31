"""Test all saved models on the test days."""
import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score, precision_score, recall_score

from src.preprocess import DATA_DIR, FEATURES, LABELS, MODEL_DIR, TARGET, logger
from src.train import MODELS


def main():
    test = pd.read_csv(DATA_DIR / "test.csv")
    actual = test[TARGET]

    rows = []
    for name in [*MODELS, "final_model"]:
        pred = joblib.load(MODEL_DIR / f"{name}.joblib").predict(test[FEATURES])
        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(actual, pred),
            "Precision": precision_score(actual, pred, average="macro"),
            "Recall": recall_score(actual, pred, average="macro"),
            "F1": f1_score(actual, pred, average="macro"),
        })

    # pred now holds the predictions of the final model
    logger.info("%s", pd.DataFrame(rows).sort_values("F1", ascending=False).round(4).to_string(index=False))
    logger.info("\nFinal model:\n%s", classification_report(actual, pred, labels=LABELS, digits=3))


if __name__ == "__main__":
    main()
