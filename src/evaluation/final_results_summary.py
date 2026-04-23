from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parents[2]

REPORTS_DIR = BASE_DIR / "outputs" / "reports"
FIGURES_DIR = BASE_DIR / "outputs" / "figures"

RF_METRICS_FILE = REPORTS_DIR / "random_forest_metrics.json"
DRIFT_FILE = REPORTS_DIR / "concept_drift_metrics.json"
TUNED_FILE = REPORTS_DIR / "tuned_model_results.json"
FEATURE_FILE = REPORTS_DIR / "feature_importance.csv"

REPORTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def load_json(path):
    if path.exists():
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


def main():
    rf_metrics = load_json(RF_METRICS_FILE)
    drift_metrics = load_json(DRIFT_FILE)
    tuned_metrics = load_json(TUNED_FILE)

    feature_df = pd.read_csv(FEATURE_FILE) if FEATURE_FILE.exists() else pd.DataFrame()

    summary_rows = []

    if rf_metrics:
        summary_rows.append({
            "experiment": "Baseline Random Forest",
            "accuracy": rf_metrics.get("accuracy"),
            "roc_auc": rf_metrics.get("roc_auc"),
            "notes": "Initial train/test evaluation"
        })

    if drift_metrics:
        summary_rows.append({
            "experiment": "Concept Drift Evaluation",
            "accuracy": drift_metrics.get("accuracy"),
            "roc_auc": drift_metrics.get("roc_auc"),
            "notes": "Early batch train / late batch test"
        })

    if tuned_metrics:
        summary_rows.append({
            "experiment": "Tuned Random Forest",
            "accuracy": None,
            "roc_auc": None,
            "notes": str(tuned_metrics.get("best_parameters"))
        })

    summary_df = pd.DataFrame(summary_rows)
    summary_csv = REPORTS_DIR / "final_model_summary.csv"
    summary_df.to_csv(summary_csv, index=False)

    print("\nFinal experiment summary:\n")
    print(summary_df)

    if not feature_df.empty:
        top_features = feature_df.head(5).copy()
        top_features_csv = REPORTS_DIR / "top_5_features.csv"
        top_features.to_csv(top_features_csv, index=False)

        plt.figure(figsize=(8, 5))
        plt.barh(top_features["feature"], top_features["importance"])
        plt.gca().invert_yaxis()
        plt.title("Top 5 Most Important Features")
        plt.xlabel("Importance")
        plt.ylabel("Feature")
        plt.tight_layout()
        plt.savefig(FIGURES_DIR / "top_5_features.png", bbox_inches="tight")
        plt.close()

        print("\nTop 5 features:\n")
        print(top_features)

    if not summary_df.empty:
        plot_df = summary_df.dropna(subset=["accuracy"]).copy()

        if not plot_df.empty:
            plt.figure(figsize=(8, 5))
            plt.bar(plot_df["experiment"], plot_df["accuracy"])
            plt.title("Accuracy Comparison Across Experiments")
            plt.xlabel("Experiment")
            plt.ylabel("Accuracy")
            plt.xticks(rotation=15)
            plt.tight_layout()
            plt.savefig(FIGURES_DIR / "final_accuracy_comparison.png", bbox_inches="tight")
            plt.close()

    final_text_report = REPORTS_DIR / "final_evaluation_report.txt"
    with open(final_text_report, "w", encoding="utf-8") as f:
        f.write("Final Evaluation Summary\n")
        f.write("========================\n\n")
        f.write(summary_df.to_string(index=False))
        f.write("\n\n")

        if not feature_df.empty:
            f.write("Top 5 Features\n")
            f.write("--------------\n")
            f.write(feature_df.head(5).to_string(index=False))
            f.write("\n")

    print(f"\n[OK] Summary CSV saved: {summary_csv}")
    print(f"[OK] Final text report saved: {final_text_report}")
    print(f"[OK] Accuracy figure saved: {FIGURES_DIR / 'final_accuracy_comparison.png'}")
    print(f"[OK] Top feature figure saved: {FIGURES_DIR / 'top_5_features.png'}")


if __name__ == "__main__":
    main()
