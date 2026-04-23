from pathlib import Path
import json

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    roc_auc_score,
    RocCurveDisplay
)
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_FILE = BASE_DIR / "data" / "processed" / "dataset_v1.csv"
MODELS_DIR = BASE_DIR / "outputs" / "models"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"

MODELS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def load_dataset() -> pd.DataFrame:
    df = pd.read_csv(DATA_FILE)
    print("\n[INFO] Raw dataset shape:", df.shape)
    print(df.head())
    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    numeric_columns = [
        "hardware_concurrency",
        "device_memory",
        "screen_width",
        "screen_height",
        "plugins_length",
        "mime_types_length",
        "touch_points",
        "webdriver_flag",
        "network_event_count",
        "script_response_count"
    ]

    for col in numeric_columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            df[col] = df[col].fillna(0)

    categorical_columns = [
        "language",
        "webgl_vendor",
        "webgl_renderer",
        "page_title",
        "url"
    ]

    for col in categorical_columns:
        if col in df.columns:
            df[col] = df[col].fillna("unknown").astype(str)

    df = df.drop_duplicates()
    print("\n[INFO] Cleaned dataset shape:", df.shape)
    return df


def engineer_features(df: pd.DataFrame):
    if "label" not in df.columns:
        raise ValueError("Dataset must contain a 'label' column.")

    y = df["label"].astype(int)
    X = df.drop(columns=["label"])

    categorical_columns = X.select_dtypes(include=["object"]).columns.tolist()
    X_encoded = pd.get_dummies(X, columns=categorical_columns, drop_first=False)

    print("\n[INFO] Encoded feature matrix shape:", X_encoded.shape)
    return X_encoded, y


def train_model(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.3,
        random_state=42,
        stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    return model, X_test, y_test, y_pred, y_proba, X.columns


def evaluate_model(y_test, y_pred, y_proba):
    acc = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)
    report_text = classification_report(y_test, y_pred)
    report_dict = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred)

    print("\n[RESULT] Accuracy:", round(acc, 4))
    print("[RESULT] ROC-AUC:", round(roc_auc, 4))
    print("\n[RESULT] Classification Report:\n")
    print(report_text)

    metrics = {
        "accuracy": acc,
        "roc_auc": roc_auc,
        "classification_report": report_dict,
        "confusion_matrix": cm.tolist()
    }

    with open(REPORTS_DIR / "random_forest_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    plt.figure()
    ConfusionMatrixDisplay(confusion_matrix=cm).plot()
    plt.title("Random Forest Confusion Matrix")
    plt.savefig(FIGURES_DIR / "random_forest_confusion_matrix.png", bbox_inches="tight")
    plt.close()

    plt.figure()
    RocCurveDisplay.from_predictions(y_test, y_proba)
    plt.title("Random Forest ROC Curve")
    plt.savefig(FIGURES_DIR / "random_forest_roc_curve.png", bbox_inches="tight")
    plt.close()


def save_model(model, feature_columns):
    joblib.dump(model, MODELS_DIR / "random_forest_model.joblib")
    joblib.dump(list(feature_columns), MODELS_DIR / "feature_columns.joblib")
    print(f"\n[OK] Model saved in: {MODELS_DIR}")


def save_feature_importance(model, feature_columns):
    fi = pd.DataFrame({
        "feature": feature_columns,
        "importance": model.feature_importances_
    }).sort_values("importance", ascending=False)

    fi.to_csv(REPORTS_DIR / "random_forest_feature_importance.csv", index=False)
    print("\nTop 10 features:")
    print(fi.head(10))


def main():
    df = load_dataset()
    df = clean_dataset(df)
    X, y = engineer_features(df)
    model, X_test, y_test, y_pred, y_proba, feature_columns = train_model(X, y)
    evaluate_model(y_test, y_pred, y_proba)
    save_model(model, feature_columns)
    save_feature_importance(model, feature_columns)


if __name__ == "__main__":
    main()
