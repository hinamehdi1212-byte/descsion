# STEP 1: LOAD AND CLEAN THE DATA
from pathlib import Path
import numpy as np
import pandas as pd

# the folder where this file is saved
BASE = Path(__file__).parent


def load_data():
    file = BASE / "data" / "raw" / "data.csv"

    if not file.exists():
        raise FileNotFoundError(f"File not found: {file}")

    print("Reading file:", file)
    try:
        return pd.read_csv(file)
    except UnicodeDecodeError:
        return pd.read_csv(file, encoding="latin1")


def clean_data(df):
    print("Shape before cleaning:", df.shape)

    # remove extra spaces from column names
    df.columns = [str(col).strip() for col in df.columns]

    # remove completely empty rows and columns
    df = df.dropna(how="all")
    df = df.dropna(axis=1, how="all")

    for col in df.select_dtypes(exclude=["number", "datetime", "bool"]).columns:
        # remove extra spaces, and treat blank words as missing
        text = df[col].map(lambda x: str(x).strip() if pd.notna(x) else np.nan)
        text = text.replace(["", "?", "NA", "N/A", "null", "nan", "-"], np.nan)

        # if the column is really numbers written as text, change it to numbers
        numbers = pd.to_numeric(text, errors="coerce")
        if numbers.notna().sum() == text.notna().sum():
            df[col] = numbers
        else:
            df[col] = text

    # remove duplicate rows
    df = df.drop_duplicates()

    print("Shape after cleaning:", df.shape)
    print("Missing values:")
    print(df.isnull().sum())

    # save the clean data
    folder = BASE / "data" / "processed"
    folder.mkdir(parents=True, exist_ok=True)
    df.to_csv(folder / "clean_data.csv", index=False)

    return df