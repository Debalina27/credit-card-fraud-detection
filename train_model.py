"""Train and evaluate a credit card fraud detection model.

Uses Transaction.csv only. Transactions are split by time: the oldest 70% train
the model, the next 15% choose the alert threshold, and the newest 15% are used
once, for the final test.

Run with: python train_model.py
"""

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # save charts without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    average_precision_score,
    classification_report,
    confusion_matrix,
    fbeta_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "Transaction.csv"
OUTPUT_DIR = ROOT / "outputs"
TARGET = "Fraud"
NOT_FEATURES = [
    "Transaction ID", "Date", "Time", "DateTime", "Shipping Address", TARGET
]
TRAIN_SHARE = 0.70
VALIDATION_SHARE = 0.15


def load_and_prepare(path: Path) -> pd.DataFrame:
    """Load the transactions, clean them and add time-based features."""
    df = pd.read_csv(path)
    missing = {"Date", "Time", "Amount", TARGET} - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing columns: {sorted(missing)}")

    df["DateTime"] = pd.to_datetime(
        df["Date"].astype(str).str.strip()
        + " " + df["Time"].astype(str).str.strip(),
        format="%d-%b-%y %H",
        errors="coerce",
    )
    df["Amount"] = pd.to_numeric(
        df["Amount"].astype(str).str.replace("[£,]", "", regex=True),
        errors="coerce",
    )
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=["DateTime", "Amount", TARGET])
    df = df[df[TARGET].isin([0, 1])].copy()
    df[TARGET] = df[TARGET].astype(int)

    # A stable sort gives the same split on every computer.
    df = df.sort_values("DateTime", kind="stable").reset_index(drop=True)

    df["Hour"] = df["DateTime"].dt.hour
    df["WeekdayIndex"] = df["DateTime"].dt.weekday
    df["IsNight"] = df["Hour"].between(0, 6).astype(int)
    df["LogAmount"] = np.log1p(df["Amount"].clip(lower=0))

    # Activity across all cards. closed="left" leaves out the current hour, so
    # a transaction only sees earlier ones.
    amounts = df.set_index("DateTime")["Amount"]
    for hours in (1, 24):
        window = amounts.rolling(f"{hours}h", closed="left")
        df[f"TxnsLast{hours}H"] = window.count().to_numpy()
        df[f"AmtLast{hours}H"] = window.sum().to_numpy()

    return df


def encode(train: pd.DataFrame, *others: pd.DataFrame) -> list[pd.DataFrame]:
    """One-hot encode using only the categories seen in training."""
    def dummies(part, **options):
        features = part.drop(columns=NOT_FEATURES, errors="ignore")
        text = features.select_dtypes(exclude="number").columns.tolist()
        return pd.get_dummies(features, columns=text, dtype=int, **options)

    encoded = [dummies(train, drop_first=True)]
    columns = encoded[0].columns
    # Keep every category here and let reindex pick the training columns.
    encoded += [
        dummies(part).reindex(columns=columns, fill_value=0)
        for part in others
    ]
    return [part.fillna(0) for part in encoded]


def best_f2_threshold(y_true, probabilities) -> float:
    """Return the threshold with the highest F2-score (recall counts more)."""
    precision, recall, thresholds = precision_recall_curve(
        y_true, probabilities
    )
    precision, recall = precision[:-1], recall[:-1]
    f2 = 5 * precision * recall / np.maximum(4 * precision + recall, 1e-12)
    return float(thresholds[np.argmax(f2)])


def evaluate(y_true, probabilities, threshold: float) -> dict:
    predicted = (probabilities >= threshold).astype(int)
    return {
        "threshold": threshold,
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "f2": float(fbeta_score(y_true, predicted, beta=2, zero_division=0)),
        "confusion_matrix_labels_0_1": confusion_matrix(
            y_true, predicted, labels=[0, 1]
        ).tolist(),
        "classification_report": classification_report(
            y_true, predicted, output_dict=True, zero_division=0
        ),
    }


def save_charts(y_true, probabilities, threshold, importance) -> None:
    def save(name):
        plt.tight_layout()
        plt.savefig(OUTPUT_DIR / name, dpi=150)
        plt.close()

    ConfusionMatrixDisplay.from_predictions(
        y_true, probabilities >= threshold,
        display_labels=["Legitimate", "Fraud"], cmap="Blues", values_format=",",
    )
    plt.title(f"Test set, threshold {threshold:.3f}")
    save("confusion_matrix.png")

    PrecisionRecallDisplay.from_predictions(y_true, probabilities)
    plt.title("Precision-recall curve, test set")
    save("precision_recall_curve.png")

    RocCurveDisplay.from_predictions(y_true, probabilities)
    plt.title("ROC curve, test set")
    save("roc_curve.png")

    top = importance.head(15).iloc[::-1]
    plt.figure(figsize=(9, 6))
    plt.barh(top["feature"], top["importance"])
    plt.xlabel("Importance")
    plt.title("Top 15 features")
    save("feature_importance.png")


def main() -> None:
    df = load_and_prepare(DATA_PATH)
    train_end = int(len(df) * TRAIN_SHARE)
    validation_end = int(len(df) * (TRAIN_SHARE + VALIDATION_SHARE))
    train = df.iloc[:train_end]
    validation = df.iloc[train_end:validation_end]
    test = df.iloc[validation_end:]

    x_train, x_validation, x_test = encode(train, validation, test)

    model = RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=42, n_jobs=-1
    )
    model.fit(x_train, train[TARGET])

    validation_scores = model.predict_proba(x_validation)[:, 1]
    threshold = best_f2_threshold(validation[TARGET], validation_scores)

    test_scores = model.predict_proba(x_test)[:, 1]
    chosen = evaluate(validation[TARGET], validation_scores, threshold)
    default = evaluate(test[TARGET], test_scores, 0.5)
    tuned = evaluate(test[TARGET], test_scores, threshold)

    metrics = {
        "dataset": DATA_PATH.name,
        "rows_used": len(df),
        "split_method": "chronological 70% train / 15% validation / 15% test",
        "training_rows": len(train),
        "validation_rows": len(validation),
        "testing_rows": len(test),
        "fraud_rate_train": float(train[TARGET].mean()),
        "fraud_rate_validation": float(validation[TARGET].mean()),
        "fraud_rate_test": float(test[TARGET].mean()),
        "feature_count": x_train.shape[1],
        "threshold_selection": "maximum F2 on validation set only",
        "selected_threshold": threshold,
        "validation_threshold_metrics": {
            f"validation_{name}": chosen[name]
            for name in ("f2", "precision", "recall")
        },
        "test_default_threshold_0_5": default,
        "test_tuned_threshold": tuned,
        "test_average_precision": float(
            average_precision_score(test[TARGET], test_scores)
        ),
        "test_roc_auc": float(roc_auc_score(test[TARGET], test_scores)),
    }

    importance = pd.DataFrame({
        "feature": x_train.columns,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    predictions = test[["Transaction ID", "DateTime", "Amount", TARGET]].assign(
        Predicted_Fraud_Default_0_5=(test_scores >= 0.5).astype(int),
        Predicted_Fraud_Tuned=(test_scores >= threshold).astype(int),
        Fraud_Probability=test_scores,
    )

    OUTPUT_DIR.mkdir(exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "feature_columns": x_train.columns.tolist(),
            "threshold": threshold,
        },
        OUTPUT_DIR / "fraud_model.joblib",
    )
    (OUTPUT_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    importance.to_csv(OUTPUT_DIR / "feature_importance.csv", index=False)
    predictions.to_csv(OUTPUT_DIR / "fraud_predictions.csv", index=False)
    save_charts(test[TARGET], test_scores, threshold, importance)

    print(f"Rows: {len(df):,} | Train: {len(train):,} | "
          f"Validation: {len(validation):,} | Test: {len(test):,}")
    print(f"Features: {x_train.shape[1]}")
    print(f"Threshold chosen on validation data: {threshold:.6f}")
    for name, result in (("0.50", default), ("tuned", tuned)):
        print(f"Test, {name} threshold: precision {result['precision']:.4f}, "
              f"recall {result['recall']:.4f}, F2 {result['f2']:.4f}, "
              f"confusion matrix {result['confusion_matrix_labels_0_1']}")
    print(f"Average precision: {metrics['test_average_precision']:.4f}")
    print(f"ROC-AUC: {metrics['test_roc_auc']:.4f}")
    print(f"Saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
