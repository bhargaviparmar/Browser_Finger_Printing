from pathlib import Path
import json

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score
)


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_FILE = BASE_DIR / "data" / "processed" / "dataset_v1.csv"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_and_sort_dataset():
    df = pd.read_csv(DATA_FILE)

    if "timestamp" not in df.columns:
        raise ValueError("Dataset must contain a 'timestamp' column for drift testing.")

    if "label" not in df.columns:
        raise ValueError("Dataset must contain a 'label' column.")

    if df["label"].nunique() < 2:
        raise ValueError("Dataset must contain at least two classes.")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.sort_values("timestamp").reset_index(drop=True)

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


def split_early_vs_late(df: pd.DataFrame):
    min_index = max(2, int(len(df) * 0.5))
    max_index = len(df) - 2

    for split_index in range(min_index, max_index + 1):
        train_df = df.iloc[:split_index].copy()
        test_df = df.iloc[split_index:].copy()

        if train_df["label"].nunique() >= 2 and test_df["label"].nunique() >= 2:
            X_train = train_df.drop(columns=["label", "timestamp"])
            y_train = train_df["label"].astype(int)

            X_test = test_df.drop(columns=["label", "timestamp"])
            y_test = test_df["label"].astype(int)

            print(f"[INFO] Using split index: {split_index}")
            print(f"[INFO] Train size: {len(train_df)}, Test size: {len(test_df)}")
            print(f"[INFO] Train labels:\n{train_df['label'].value_counts()}")
            print(f"[INFO] Test labels:\n{test_df['label'].value_counts()}")

            return X_train, X_test, y_train, y_test, train_df, test_df

    raise ValueError(
        "Could not find a valid time-based split where both early and late batches contain both classes. "
        "Collect more balanced data over time."
    )

def train_and_evaluate(X_train, X_test, y_train, y_test):
    preprocessor = build_preprocessor(X_train)

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            max_depth=10,
            class_weight="balanced",
            random_state=42
        ))
    ])

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)
    report_text = classification_report(y_test, y_pred)
    report_dict = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    return pipeline, accuracy, roc_auc, report_text, report_dict, cm


def save_outputs(accuracy, roc_auc, report_dict, cm, train_df, test_df):
    metrics = {
        "drift_experiment": "early_batch_train_late_batch_test",
        "train_size": len(train_df),
        "test_size": len(test_df),
        "train_time_min": str(train_df["timestamp"].min()),
        "train_time_max": str(train_df["timestamp"].max()),
        "test_time_min": str(test_df["timestamp"].min()),
        "test_time_max": str(test_df["timestamp"].max()),
        "accuracy": accuracy,
        "roc_auc": roc_auc,
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist()
    }

    with open(REPORTS_DIR / "concept_drift_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    plt.figure()
    ConfusionMatrixDisplay(confusion_matrix=cm).plot()
    plt.title("Concept Drift Test Confusion Matrix")
    plt.savefig(FIGURES_DIR / "concept_drift_confusion_matrix.png", bbox_inches="tight")
    plt.close()


def main():
    df = load_and_sort_dataset()
    X_train, X_test, y_train, y_test, train_df, test_df = split_early_vs_late(df)

    _, accuracy, roc_auc, report_text, report_dict, cm = train_and_evaluate(
        X_train, X_test, y_train, y_test
    )

    print("\n[RESULT] Early batch -> Late batch evaluation")
    print(f"[RESULT] Accuracy: {accuracy:.4f}")
    print(f"[RESULT] ROC-AUC: {roc_auc:.4f}")
    print("\n[RESULT] Classification Report:\n")
    print(report_text)

    save_outputs(accuracy, roc_auc, report_dict, cm, train_df, test_df)

    print(f"\n[OK] Saved: {REPORTS_DIR / 'concept_drift_metrics.json'}")
    print(f"[OK] Saved: {FIGURES_DIR / 'concept_drift_confusion_matrix.png'}")


if __name__ == "__main__":
    main()
