# descsion - all steps in one file
# Save this file in the descsion folder and run: python descsion.py

from pathlib import Path
import matplotlib
matplotlib.use("Agg")  # save pictures without opening windows
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE
import joblib
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, mean_absolute_error, r2_score)


# STEP 1: LOAD AND CLEAN THE DATA

# the folder where this file is saved
BASE = Path(__file__).parent


def load_data():
    raw_folder = BASE / "data" / "raw"

    # search data/raw (and folders inside it) for an Excel file
    files = [f for f in raw_folder.rglob("*.xls*") if not f.name.startswith("~$")]
    if len(files) == 0:
        raise FileNotFoundError(f"No Excel file found inside {raw_folder}")

    print("Reading file:", files[0])
    return pd.read_excel(files[0])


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
    df.to_excel(folder / "clean_data.xlsx", index=False)

    return df


# STEP 2: EDA (look at the data) - makes 5 figures

FIGURES = BASE / "figures"


def save(name):
    plt.tight_layout()
    plt.savefig(FIGURES / name)
    plt.close()
    print("Saved:", name)


def run_eda(df, target):
    FIGURES.mkdir(exist_ok=True)

    print(df.head())
    print(df.describe())

    numbers = df.select_dtypes(include="number")
    cols = list(numbers.columns[:9])  # first 9 number columns

    # Figure 1: missing values
    plt.figure(figsize=(10, 5))
    df.isnull().sum().plot(kind="bar")
    plt.title("Missing values in each column")
    save("1_missing_values.png")

    # Figure 2: target column
    plt.figure(figsize=(8, 5))
    if df[target].nunique() <= 10:
        df[target].value_counts().plot(kind="bar")
    else:
        df[target].plot(kind="hist", bins=30)
    plt.title("Target: " + target)
    save("2_target.png")

    # Figure 3: histograms
    if cols:
        numbers[cols].hist(figsize=(12, 9), bins=20)
        save("3_histograms.png")

    # Figure 4: boxplots (to see outliers)
    if cols:
        plt.figure(figsize=(12, 9))
        for i, col in enumerate(cols):
            plt.subplot(3, 3, i + 1)
            sns.boxplot(y=df[col])
            plt.title(col)
        save("4_boxplots.png")

    # Figure 5: correlation heatmap
    if numbers.shape[1] > 1:
        plt.figure(figsize=(10, 8))
        sns.heatmap(numbers.corr(), annot=numbers.shape[1] <= 12, cmap="coolwarm")
        plt.title("Correlation between number columns")
        save("5_correlation.png")


# STEP 3: PREPARE THE DATA, AUGMENT AND SMOTE


def prepare_data(df, target):
    # rows without an answer cannot be used
    df = df.dropna(subset=[target])

    X = df.drop(columns=[target])
    y = df[target]

    # text answer, or only a few different values = classification
    is_number = pd.api.types.is_numeric_dtype(y)
    classification = (not is_number) or y.nunique() <= 10

    # remove date columns, and text columns with too many different values
    for col in X.columns:
        is_date = pd.api.types.is_datetime64_any_dtype(X[col])
        is_text = not pd.api.types.is_numeric_dtype(X[col])
        is_id = col.lower() in ["id", "sr", "sr no", "s.no", "serial no"]
        if is_date or is_id or (is_text and X[col].nunique() > 20):
            print("Removing column:", col)
            X = X.drop(columns=[col])

    # change text columns into 0 and 1 columns
    X = pd.get_dummies(X, dtype=int)

    # split: 80% for training, 20% for testing
    stratify = None
    if classification and y.value_counts().min() >= 2:
        stratify = y
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=stratify
    )

    # fill missing values using the training data only
    middle = X_train.median()
    X_train = X_train.fillna(middle).fillna(0)
    X_test = X_test.fillna(middle).fillna(0)

    return X_train, X_test, y_train, y_test, classification


def augment(X_train, y_train):
    # make a copy of the training data with very small random changes
    np.random.seed(42)
    X_new = X_train.astype(float)

    for col in X_new.columns:
        if X_train[col].nunique() > 10:  # only real number columns
            noise = np.random.normal(0, 0.02 * X_train[col].std(), len(X_train))
            X_new[col] = X_new[col] + noise

    X_big = pd.concat([X_train.astype(float), X_new], ignore_index=True)
    y_big = pd.concat([y_train, y_train], ignore_index=True)

    print("Rows before augmentation:", len(X_train))
    print("Rows after augmentation:", len(X_big))
    return X_big, y_big


def apply_smote(X_train, y_train):
    print("Classes before SMOTE:")
    print(y_train.value_counts())

    smallest = y_train.value_counts().min()
    if smallest < 2 or y_train.nunique() < 2:
        print("Not enough rows for SMOTE, skipping")
        return X_train, y_train

    smote = SMOTE(random_state=42, k_neighbors=min(5, smallest - 1))
    X_res, y_res = smote.fit_resample(X_train, y_train)

    print("Classes after SMOTE:")
    print(y_res.value_counts())
    return X_res, y_res


# STEP 4: TRAIN AND TEST THE MODEL


def train_model(X_train, X_test, y_train, y_test, classification):
    if classification:
        model = DecisionTreeClassifier(max_depth=5, random_state=42)
    else:
        model = DecisionTreeRegressor(max_depth=5, random_state=42)

    model.fit(X_train, y_train)

    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)

    if classification:
        print("Train accuracy:", round(accuracy_score(y_train, train_pred), 3))
        print("Test accuracy:", round(accuracy_score(y_test, test_pred), 3))
        print("Confusion matrix:")
        print(confusion_matrix(y_test, test_pred))
        print(classification_report(y_test, test_pred, zero_division=0))
    else:
        print("Train R2:", round(r2_score(y_train, train_pred), 3))
        print("Test R2:", round(r2_score(y_test, test_pred), 3))
        print("Average error:", round(mean_absolute_error(y_test, test_pred), 3))

    folder = BASE / "model"
    folder.mkdir(exist_ok=True)
    joblib.dump(model, folder / "decision_tree.pkl")
    print("Model saved in the model folder")


# RUN THIS FILE - it runs all the steps in order

# Write the name of the column you want to predict, for example "Price"
# If you leave it as None, the LAST column is used
TARGET = None

print("\n--- STEP 1: Load and clean ---")
df = clean_data(load_data())

if TARGET is None:
    TARGET = df.columns[-1]
print("Target column:", TARGET)

print("\n--- STEP 2: EDA and figures ---")
run_eda(df, TARGET)

print("\n--- STEP 3: Prepare, augment, SMOTE ---")
X_train, X_test, y_train, y_test, classification = prepare_data(df, TARGET)
X_train, y_train = augment(X_train, y_train)
if classification:
    X_train, y_train = apply_smote(X_train, y_train)
else:
    print("Target is a number, so SMOTE is not needed")

print("\n--- STEP 4: Model ---")
train_model(X_train, X_test, y_train, y_test, classification)

print("\nDONE")