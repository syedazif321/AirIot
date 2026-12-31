"""Clean the data, split it by day and save the files used for training."""
import logging
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

ROOT = Path(__file__).parent.parent
RAW_FILE = ROOT / "Dataset/All_Buses_Combined_Dataset/All_Buses_FinalData.csv"
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

SEED = 42
FEATURES = ["RAW PM2.5", "Bus Route", "Month"]
TARGET = "Category"
BINS = [-1, 30, 60, 90, 120, 1000]
LABELS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor"]


def load_data():
    if not RAW_FILE.exists():
        raise FileNotFoundError(f"Dataset not found: {RAW_FILE}")
    df = pd.read_csv(RAW_FILE)
    df["Date"] = pd.to_datetime(df["Datestamp"], format="%d-%m-%Y")
    df["Month"] = df["Date"].dt.month
    df[TARGET] = pd.cut(df["CALIBRATED PM2.5"], bins=BINS, labels=LABELS)
    return df


def split_by_day(df):
    """Put each whole day in only one of train, validation or test."""
    days = df[["Date", "Month"]].drop_duplicates()
    test_days = days.groupby("Month").sample(frac=0.15, random_state=SEED)["Date"]
    other_days = days[~days["Date"].isin(test_days)]
    val_days = other_days.groupby("Month").sample(frac=0.18, random_state=SEED)["Date"]

    is_test = df["Date"].isin(test_days)
    is_val = df["Date"].isin(val_days)
    return df[~is_test & ~is_val], df[is_val], df[is_test]


def build_preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), ["RAW PM2.5"]),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["Bus Route", "Month"]),
    ])


def main():
    DATA_DIR.mkdir(exist_ok=True)
    MODEL_DIR.mkdir(exist_ok=True)

    train, val, test = split_by_day(load_data())
    for name, part in [("train", train), ("val", val), ("test", test)]:
        part[["Date"] + FEATURES + [TARGET]].to_csv(DATA_DIR / f"{name}.csv", index=False)
        logger.info("%s: %d rows", name, len(part))

    preprocessor = build_preprocessor().fit(train[FEATURES])
    joblib.dump(preprocessor, MODEL_DIR / "preprocessor.joblib")


if __name__ == "__main__":
    main()
