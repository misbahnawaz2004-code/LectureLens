
import pandas as pd
import joblib

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.tree import DecisionTreeClassifier
from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


data = pd.read_csv("labelled_slides_cleaned.csv")

data = data.dropna(subset=["Slide Text", "Priority"])

data["Slide Text"] = data["Slide Text"].astype(str)
data["Priority"] = data["Priority"].astype(str).str.strip()

data = data[data["Slide Text"].str.strip() != ""]
data = data.reset_index(drop=True)

X = data["Slide Text"]
y = data["Priority"]


print("\n===== DATASET INFORMATION =====")
print("Total Slides:", len(data))

print("\nPriority Distribution:")
print(y.value_counts())


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


baseline = DummyClassifier(strategy="most_frequent")

baseline.fit(X_train, y_train)

baseline_predictions = baseline.predict(X_test)

print("\n===== BASELINE RESULTS =====")

print(
    "Baseline Macro F1:",
    f1_score(y_test, baseline_predictions, average="macro")
)


pipeline = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            ngram_range=(1, 2),
            sublinear_tf=True
        )
    ),
    (
        "classifier",
        DecisionTreeClassifier(random_state=42)
    )
])


parameters = {
    "tfidf__max_features": [1000, 2000, 3000],
    "tfidf__min_df": [1, 2],
    "classifier__max_depth": [None, 5, 10, 15, 20],
    "classifier__min_samples_split": [2, 5, 10],
    "classifier__min_samples_leaf": [1, 2, 4],
    "classifier__class_weight": [None, "balanced"]
}


cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)


grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=parameters,
    scoring="f1_macro",
    cv=cv,
    n_jobs=-1
)


print("\nTraining Machine Learning Model...")

grid_search.fit(X_train, y_train)

best_model = grid_search.best_estimator_


predictions = best_model.predict(X_test)


print("\n===== MODEL RESULTS =====")

print("Best Parameters:")
print(grid_search.best_params_)

print("\nCross Validation Macro F1:")
print(grid_search.best_score_)

print("\nTest Accuracy:")
print(accuracy_score(y_test, predictions))

print("\nTest Macro F1:")
print(f1_score(y_test, predictions, average="macro"))


print("\n===== CLASSIFICATION REPORT =====")

print(
    classification_report(
        y_test,
        predictions,
        zero_division=0
    )
)


print("\n===== CONFUSION MATRIX =====")

print(
    confusion_matrix(
        y_test,
        predictions,
        labels=best_model.classes_
    )
)


print("\n===== PREDICTED PRIORITY COUNTS =====")

print(pd.Series(predictions).value_counts())


results = data.loc[
    X_test.index,
    ["PDF Name", "Slide Number"]
].copy()

results["Slide Text"] = X_test
results["Actual Priority"] = y_test
results["Predicted Priority"] = predictions


incorrect = results[
    results["Actual Priority"] != results["Predicted Priority"]
].copy()


incorrect.to_csv("incorrect_predictions.csv", index=False)


print("\nIncorrect Predictions:", len(incorrect))
print("Saved in incorrect_predictions.csv")


joblib.dump(best_model, "lecture_lens_model.pkl")

print("\nMachine Learning Model Saved Successfully!")
