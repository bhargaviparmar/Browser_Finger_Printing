from pathlib import Path
import json

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_FILE = BASE_DIR / "data" / "processed" / "dataset_v1.csv"
OUTPUT_DIR = BASE_DIR / "outputs" / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset():
    df = pd.read_csv(DATA_FILE)

    X = df.drop(columns=["label", "timestamp"])
    y = df["label"]

    X = X.dropna(axis=1, how="all")

    return X, y


def build_pipeline(X):
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "string"]).columns.tolist()

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(random_state=42))
    ])

    return pipeline


def main():

    X, y = load_dataset()

    pipeline = build_pipeline(X)

    param_grid = {
        "classifier__n_estimators": [100, 200, 300],
        "classifier__max_depth": [5, 10, None],
        "classifier__min_samples_split": [2, 4],
        "classifier__min_samples_leaf": [1, 2]
    }

    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=3,
        scoring="f1",
        n_jobs=-1
    )

    grid_search.fit(X, y)

    best_model = grid_search.best_estimator_

    print("\nBest parameters:")
    print(grid_search.best_params_)

    y_pred = best_model.predict(X)

    report = classification_report(y, y_pred)

    print("\nClassification Report:\n")
    print(report)

    results = {
        "best_parameters": grid_search.best_params_,
        "classification_report": report
    }

    output_file = OUTPUT_DIR / "tuned_model_results.json"

    with open(output_file, "w") as f:
        json.dump(results, f, indent=4)

    print(f"\n[OK] Results saved: {output_file}")


if __name__ == "__main__":
    main()
