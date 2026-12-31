# Clean the data, split it by day and save it for training
import logging
import os

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logging.basicConfig(level=logging.INFO, format="%(message)s")

FEATURES = ["RAW PM2.5", "Bus Route", "Month"]
LABELS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor"]


def load_data():
    df = pd.read_csv("Dataset/All_Buses_Combined_Dataset/All_Buses_FinalData.csv")
    df["Date"] = pd.to_datetime(df["Datestamp"], format="%d-%m-%Y")
    df["Month"] = df["Date"].dt.month
    df["Category"] = pd.cut(df["CALIBRATED PM2.5"], bins=[-1, 30, 60, 90, 120, 1000], labels=LABELS)
    return df


def split_by_day(df):
    # each day goes into only one of train, validation or test
    days = df[["Date", "Month"]].drop_duplicates()
    test_days = days.groupby("Month").sample(frac=0.15, random_state=42)["Date"]
    other_days = days[~days["Date"].isin(test_days)]
    val_days = other_days.groupby("Month").sample(frac=0.18, random_state=42)["Date"]

    test = df[df["Date"].isin(test_days)]
    val = df[df["Date"].isin(val_days)]
    train = df[~df["Date"].isin(test_days) & ~df["Date"].isin(val_days)]
    return train, val, test


def make_preprocessor():
    return ColumnTransformer([
        ("num", StandardScaler(), ["RAW PM2.5"]),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["Bus Route", "Month"]),
    ])


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    train, val, test = split_by_day(load_data())
    logging.info("Train: %d, Validation: %d, Test: %d", len(train), len(val), len(test))

    columns = ["Date"] + FEATURES + ["Category"]
    train[columns].to_csv("data/train.csv", index=False)
    val[columns].to_csv("data/val.csv", index=False)
    test[columns].to_csv("data/test.csv", index=False)

    preprocessor = make_preprocessor()
    preprocessor.fit(train[FEATURES])
    joblib.dump(preprocessor, "models/preprocessor.joblib")
