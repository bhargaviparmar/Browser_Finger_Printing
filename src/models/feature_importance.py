from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_FILE = BASE_DIR / "data" / "processed" / "dataset_v1.csv"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"
REPORTS_DIR = BASE_DIR / "outputs" / "reports"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    df = pd.read_csv(DATA_FILE)

    X = df.drop(columns=["label", "timestamp"], errors="ignore")
    y = df["label"].astype(int)

    X = X.dropna(axis=1, how="all")

    categorical_columns = X.select_dtypes(include=["object", "string"]).columns.tolist()
    X_encoded = pd.get_dummies(X, columns=categorical_columns, drop_first=False)

    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y, test_size=0.3, random_state=42, stratify=y
    )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=5,
        min_samples_split=2,
        min_samples_leaf=1,
        random_state=42
    )

    model.fit(X_train, y_train)

    importances = pd.DataFrame({
        "feature": X_encoded.columns,
        "importance": model.feature_importances_
    }).sort_values(by="importance", ascending=False)

    print("\nTop 10 important features:\n")
    print(importances.head(10))

    importances.to_csv(REPORTS_DIR / "feature_importance.csv", index=False)

    top_n = 10
    top_features = importances.head(top_n)

    plt.figure(figsize=(10, 6))
    plt.barh(top_features["feature"], top_features["importance"])
    plt.gca().invert_yaxis()
    plt.title("Top 10 Feature Importances")
    plt.xlabel("Importance Score")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "feature_importance.png", bbox_inches="tight")
    plt.close()

    print(f"\n[OK] CSV saved: {REPORTS_DIR / 'feature_importance.csv'}")
    print(f"[OK] Figure saved: {FIGURES_DIR / 'feature_importance.png'}")


if __name__ == "__main__":
    main()
