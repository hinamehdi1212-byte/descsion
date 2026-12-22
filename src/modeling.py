# STEP 4: TRAIN AND TEST THE MODEL
import joblib
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, mean_absolute_error, r2_score)
from cleaning import BASE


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