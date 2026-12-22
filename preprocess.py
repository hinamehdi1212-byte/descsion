# STEP 3: PREPARE THE DATA, AUGMENT AND SMOTE
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE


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