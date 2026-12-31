# Clean the data, split it by day and save it for training
import logging
import os

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logging.basicConfig(level=logging.INFO, format="%(message)s")

NUMBERS = ["RAW PM2.5", "RAW PM10", "Temperature(C)", "Humidity(%)", "Speed", "Latitude", "Longitude", "Hour"]
CATEGORIES = ["Bus Route", "Month"]
FEATURES = NUMBERS + CATEGORIES
LABELS = ["Good", "Satisfactory", "Moderate", "Poor", "Very Poor"]


def load_data():
    df = pd.read_csv("Dataset/All_Buses_Combined_Dataset/All_Buses_FinalData.csv")
    df["Date"] = pd.to_datetime(df["Datestamp"], format="%d-%m-%Y")
    df["Month"] = df["Date"].dt.month
    df["Hour"] = df["Timestamp"].str[:2].astype(int)
    df["Category"] = pd.cut(df["CALIBRATED PM2.5"], bins=[-1, 30, 60, 90, 120, 1000], labels=LABELS)
    return df


def remove_faulty_rows(df):
    # one sensor gave impossible temperatures, and 2 speeds are impossible for a bus
    good = df["Temperature(C)"].between(5, 60) & (df["Speed"] <= 100)
    return df[good]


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
        ("num", StandardScaler(), NUMBERS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORIES),
    ])


if __name__ == "__main__":
    os.makedirs("data", exist_ok=True)

    train, val, test = split_by_day(remove_faulty_rows(load_data()))
    logging.info("Train: %d, Validation: %d, Test: %d", len(train), len(val), len(test))

    columns = ["Date"] + FEATURES + ["Category"]
    train[columns].to_csv("data/train.csv", index=False)
    val[columns].to_csv("data/val.csv", index=False)
    test[columns].to_csv("data/test.csv", index=False)
