import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report
)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

FEATURES = [
    "attendance_pct", "study_hours_week", "assignment_avg", "mid_exam_mark",
    "lab_hours_week", "part_time_job", "internet_access", "distance_km",
    "al_stream", "sleep_hours"
]
NUMERIC = [
    "attendance_pct", "study_hours_week", "assignment_avg", "mid_exam_mark",
    "lab_hours_week", "distance_km", "sleep_hours"
]
CATEGORICAL = ["part_time_job", "internet_access", "al_stream"]

def main():
    parser = argparse.ArgumentParser(description="Train the student exam result model.")
    parser.add_argument("--data", default="data/student_results.csv", help="Path to authorized CSV dataset")
    parser.add_argument("--model-out", default="models/student_exam_predictor.joblib")
    parser.add_argument("--report-out", default="reports/training_metrics.json")
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {data_path}. Place your authorized CSV there or pass --data."
        )

    df = pd.read_csv(data_path)
    required = ["student_id", "final_result"] + FEATURES
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Dataset is missing columns: " + ", ".join(missing))

    before = len(df)
    df = df.drop_duplicates().copy()
    exact_duplicates_removed = before - len(df)

    # Remove repeated student IDs only when their feature and target records agree.
    conflicts = []
    for student_id, group in df.groupby("student_id", dropna=False):
        if len(group.drop(columns=["student_id"]).drop_duplicates()) > 1:
            conflicts.append(str(student_id))
    if conflicts:
        raise ValueError(
            "Conflicting records exist for student IDs: " + ", ".join(conflicts[:20]) +
            ". Resolve these records before training. No records were silently discarded."
        )
    df = df.drop_duplicates(subset=["student_id"], keep="first").copy()
    df = df.dropna(subset=["final_result"])
    df["final_result"] = df["final_result"].astype(str).str.strip().str.title()

    unexpected = sorted(set(df["final_result"].unique()) - {"Pass", "Fail"})
    if unexpected:
        raise ValueError(f"Unexpected final_result labels: {unexpected}")

    X = df[FEATURES].copy()
    y = df["final_result"].map({"Fail": 0, "Pass": 1}).astype(int)
    if y.nunique() != 2:
        raise ValueError("Both Pass and Fail classes are required.")

    preprocessor = ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), NUMERIC),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), CATEGORICAL)
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=400, max_depth=10, min_samples_split=5,
            class_weight="balanced", random_state=42, n_jobs=-1
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    pipeline.fit(X_train, y_train)
    predicted = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)
    classes = list(pipeline.named_steps["classifier"].classes_)
    fail_prob = probabilities[:, classes.index(0)]

    metrics = {
        "records_after_cleaning": int(len(df)),
        "exact_duplicate_rows_removed": int(exact_duplicates_removed),
        "train_records": int(len(X_train)),
        "test_records": int(len(X_test)),
        "accuracy": float(accuracy_score(y_test, predicted)),
        "fail_precision": float(precision_score(y_test, predicted, pos_label=0, zero_division=0)),
        "fail_recall": float(recall_score(y_test, predicted, pos_label=0, zero_division=0)),
        "fail_f1": float(f1_score(y_test, predicted, pos_label=0, zero_division=0)),
        "fail_roc_auc": float(roc_auc_score((y_test == 0).astype(int), fail_prob)),
        "confusion_matrix_labels": ["Actual Fail", "Actual Pass"],
        "confusion_matrix": confusion_matrix(y_test, predicted, labels=[0, 1]).tolist(),
        "classification_report": classification_report(
            y_test, predicted, target_names=["Fail", "Pass"], output_dict=True, zero_division=0
        )
    }

    model_out = Path(args.model_out)
    report_out = Path(args.report_out)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, model_out, compress=3)
    report_out.write_text(json.dumps(metrics, indent=2))

    print("Training complete.")
    print(f"Model saved to: {model_out}")
    print(f"Metrics saved to: {report_out}")
    print(json.dumps({k: v for k, v in metrics.items() if k != "classification_report"}, indent=2))

if __name__ == "__main__":
    main()
