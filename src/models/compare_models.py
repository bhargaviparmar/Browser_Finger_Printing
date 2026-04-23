from pathlib import Path
import json

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_FILE = BASE_DIR / "data" / "processed" / "dataset_v1.csv"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset():
    df = pd.read_csv(DATA_FILE)

    if "label" not in df.columns:
        raise ValueError("Dataset must contain a 'label' column.")

    if df["label"].nunique() < 2:
        raise ValueError("Dataset must contain at least two classes in 'label'.")

    return df


def build_preprocessor(X: pd.DataFrame):
    numeric_features = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "string"]).columns.tolist()

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    return preprocessor


def evaluate_models(X, y):
    preprocessor = build_preprocessor(X)

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            class_weight="balanced",
            random_state=42
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=42
        )
    }

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc"
    }

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    results = []

    for model_name, model in models.items():
        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("classifier", model)
        ])

        scores = cross_validate(
            pipeline,
            X,
            y,
            cv=cv,
            scoring=scoring,
            return_train_score=False
        )

        row = {
            "model": model_name,
            "accuracy_mean": scores["test_accuracy"].mean(),
            "precision_mean": scores["test_precision"].mean(),
            "recall_mean": scores["test_recall"].mean(),
            "f1_mean": scores["test_f1"].mean(),
            "roc_auc_mean": scores["test_roc_auc"].mean()
        }

        results.append(row)

    return pd.DataFrame(results)


def save_results(results_df: pd.DataFrame):
    csv_file = REPORTS_DIR / "model_comparison_results.csv"
    json_file = REPORTS_DIR / "model_comparison_results.json"
    fig_file = FIGURES_DIR / "model_comparison_f1.png"

    results_df = results_df.sort_values(by="f1_mean", ascending=False)
    results_df.to_csv(csv_file, index=False)

    with open(json_file, "w", encoding="utf-8") as f:
        json.dump(results_df.to_dict(orient="records"), f, indent=4)

    plt.figure(figsize=(8, 5))
    plt.bar(results_df["model"], results_df["f1_mean"])
    plt.title("Model Comparison by F1 Score")
    plt.xlabel("Model")
    plt.ylabel("Mean F1 Score")
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(fig_file, bbox_inches="tight")
    plt.close()

    return csv_file, json_file, fig_file


def main():
    df = load_dataset()

    X = df.drop(columns=["label"])
    y = df["label"].astype(int)

    results_df = evaluate_models(X, y)

    print("\nModel comparison results:\n")
    print(results_df)

    csv_file, json_file, fig_file = save_results(results_df)

    print(f"\n[OK] CSV saved to: {csv_file}")
    print(f"[OK] JSON saved to: {json_file}")
    print(f"[OK] Figure saved to: {fig_file}")


if __name__ == "__main__":
    main()
