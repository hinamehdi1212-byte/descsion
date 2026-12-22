# RUN THIS FILE - it runs all the steps in order
from cleaning import load_data, clean_data
from src.eda import run_eda
from preprocess import prepare_data, augment, apply_smote
from src.modeling import train_model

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