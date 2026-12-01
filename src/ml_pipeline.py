"""Train and evaluate delivery-risk classifiers from PostgreSQL and persist predictions back."""

from pathlib import Path
import time
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from db import get_connection


PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEATURE_SQL = PROJECT_ROOT / "sql" / "02_ml_features.sql"
MODEL_DIR = PROJECT_ROOT / "models"

NUMERIC_COLS = [
    "purchase_month",
    "purchase_dow",
    "estimated_window_days",
    "approval_delay_hours",
    "item_count",
    "total_price",
    "total_freight",
    "freight_ratio",
    "total_weight_g",
    "total_volume_cm3",
    "distinct_sellers",
    "same_state_ratio",
    "max_installments",
    "total_payment_value",
]
CATEGORICAL_COLS = ["customer_state", "primary_payment_type"]


def classify_risk_tier(prob: float) -> str:
    """Map predicted late probability to a business risk tier."""
    if prob >= 0.65:
        return "HIGH"
    if prob >= 0.35:
        return "MEDIUM"
    return "LOW"


def fetch_training_data() -> tuple[pd.DataFrame, float]:
    """Query PostgreSQL directly for order features and return DataFrame + SQL ms."""
    query = FEATURE_SQL.read_text(encoding="utf-8")
    t0 = time.perf_counter()
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(query)
            rows = cur.fetchall()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    df = pd.DataFrame(rows)
    return df, elapsed_ms


def build_preprocessor() -> ColumnTransformer:
    """Create scikit-learn preprocessing pipeline for numeric and categorical columns."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, NUMERIC_COLS),
            ("cat", categorical_pipe, CATEGORICAL_COLS),
        ]
    )


def save_run_and_predictions(
    model_name: str,
    feature_source: str,
    train_rows: int,
    test_rows: int,
    metrics: dict,
    sql_extract_ms: float,
    order_ids: list[str],
    probs: list[float],
    preds: list[bool],
) -> int:
    """Persist model run metrics and per-order predictions back into PostgreSQL."""
    with get_connection() as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                INSERT INTO ml_model_runs (
                    model_name, feature_source, train_rows, test_rows,
                    accuracy, precision_score, recall_score, f1_score, roc_auc, sql_extract_ms
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                RETURNING run_id;
                """,
                (
                    model_name,
                    feature_source,
                    train_rows,
                    test_rows,
                    round(metrics["accuracy"], 4),
                    round(metrics["precision"], 4),
                    round(metrics["recall"], 4),
                    round(metrics["f1"], 4),
                    round(metrics["roc_auc"], 4),
                    round(sql_extract_ms, 2),
                ),
            )
            run_id = cur.fetchone()["run_id"]

            with cur.copy(
                """
                COPY order_risk_predictions (
                    order_id, run_id, late_probability, predicted_late, risk_tier
                ) FROM STDIN
                """
            ) as copy:
                for oid, prob, pred in zip(order_ids, probs, preds):
                    copy.write_row((oid, run_id, round(float(prob), 4), bool(pred), classify_risk_tier(float(prob))))
        conn.commit()
    return run_id


def run_training_pipeline() -> None:
    """Execute end-to-end DB -> ML -> DB training and prediction persistence."""
    df, sql_ms = fetch_training_data()
    print(f"Fetched {len(df):,} delivered orders from PostgreSQL in {sql_ms:.2f} ms")
    print(f"Late delivery rate: {df['is_late'].mean() * 100:.2f}%")

    X = df[NUMERIC_COLS + CATEGORICAL_COLS]
    y = df["is_late"].astype(int)
    order_ids = df["order_id"]

    X_train, X_test, y_train, y_test, _, oid_test = train_test_split(
        X, y, order_ids, test_size=0.20, stratify=y, random_state=42
    )

    candidates = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "RandomForestClassifier": RandomForestClassifier(
            n_estimators=150,
            max_depth=14,
            min_samples_leaf=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    best_name = None
    best_auc = -1.0
    best_pipeline = None

    for name, clf in candidates.items():
        pipe = Pipeline(steps=[("prep", build_preprocessor()), ("clf", clf)])
        pipe.fit(X_train, y_train)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = pipe.predict(X_test)

        metrics = {
            "accuracy": accuracy_score(y_test, y_pred),
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, y_prob),
        }
        run_id = save_run_and_predictions(
            model_name=name,
            feature_source="3nf_normalized_joins",
            train_rows=len(X_train),
            test_rows=len(X_test),
            metrics=metrics,
            sql_extract_ms=sql_ms,
            order_ids=oid_test.tolist(),
            probs=y_prob.tolist(),
            preds=[bool(v) for v in y_pred],
        )
        print(
            f"[{name} | run_id={run_id}] "
            f"Acc={metrics['accuracy']:.4f} Prec={metrics['precision']:.4f} "
            f"Rec={metrics['recall']:.4f} F1={metrics['f1']:.4f} AUC={metrics['roc_auc']:.4f}"
        )

        if metrics["roc_auc"] > best_auc:
            best_auc = metrics["roc_auc"]
            best_name = name
            best_pipeline = pipe

    model_path = MODEL_DIR / "best_delivery_model.joblib"
    joblib.dump({"model_name": best_name, "pipeline": best_pipeline}, model_path)
    print(f"Saved best model ({best_name}, AUC={best_auc:.4f}) to {model_path}")


if __name__ == "__main__":
    run_training_pipeline()
