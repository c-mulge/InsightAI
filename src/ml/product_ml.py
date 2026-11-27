
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px

from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "processed" / "products_cleaned.csv"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports" / "ml"
CHART_DIR = ROOT / "assets" / "charts"

for folder in [MODEL_DIR, REPORT_DIR, CHART_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD AND PREPARE PRODUCT-LEVEL DATA
# --------------------------------------------------

def load_products():
    df = pd.read_csv(DATA_PATH)

    numeric_columns = [
        "actual_price",
        "discounted_price",
        "discount_percentage",
        "rating",
        "rating_count",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # One record per product. Repeated product IDs are
    # aggregated rather than blindly deleted.
    products = (
        df.groupby("product_id", dropna=False)
        .agg(
            product_name=("product_name", "first"),
            category=("category_level_1", "first"),
            actual_price=("actual_price", "median"),
            discounted_price=("discounted_price", "median"),
            discount_percentage=("discount_percentage", "median"),
            rating=("rating", "mean"),
            rating_count=("rating_count", "max"),
        )
        .reset_index()
    )

    products["log_rating_count"] = np.log1p(
        products["rating_count"].clip(lower=0)
    )

    return products


# --------------------------------------------------
# 3. DEFINE ML FEATURES
# --------------------------------------------------

def get_features(products):
    return [
        "actual_price",
        "discounted_price",
        "discount_percentage",
        "rating",
        "log_rating_count",
    ]


# --------------------------------------------------
# 4. PRODUCT SEGMENTATION USING K-MEANS
# --------------------------------------------------

def run_segmentation(products):
    features = get_features(products)
    X = products[features]

    preprocessing = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    X_scaled = preprocessing.fit_transform(X)

    # Compare a small range of cluster counts.
    scores = {}
    max_k = min(6, len(products) - 1)

    for k in range(2, max_k + 1):
        model = KMeans(
            n_clusters=k,
            random_state=42,
            n_init=10,
        )
        labels = model.fit_predict(X_scaled)

        if len(set(labels)) > 1:
            scores[k] = silhouette_score(X_scaled, labels)

    if scores:
        best_k = max(scores, key=scores.get)
    else:
        best_k = 2

    kmeans = KMeans(
        n_clusters=best_k,
        random_state=42,
        n_init=10,
    )

    products["product_segment"] = kmeans.fit_predict(X_scaled)

    joblib.dump(
        {
            "preprocessing": preprocessing,
            "model": kmeans,
            "features": features,
        },
        MODEL_DIR / "product_segmentation.joblib",
    )

    # Cluster profiles help us understand what each
    # segment represents.
    profile = (
        products.groupby("product_segment")
        .agg(
            product_count=("product_id", "count"),
            average_actual_price=("actual_price", "mean"),
            average_discounted_price=("discounted_price", "mean"),
            average_discount=("discount_percentage", "mean"),
            average_rating=("rating", "mean"),
            average_rating_count=("rating_count", "mean"),
        )
        .round(2)
        .reset_index()
    )

    profile.to_csv(
        REPORT_DIR / "product_segment_profiles.csv",
        index=False,
    )

    # Cluster chart
    fig = px.scatter(
        products,
        x="discounted_price",
        y="rating",
        color=products["product_segment"].astype(str),
        size=products["rating_count"].fillna(0).clip(lower=1),
        hover_name="product_name",
        hover_data=["category", "discount_percentage"],
        title="Product Segmentation: Price vs Rating",
        labels={
            "discounted_price": "Discounted Price",
            "rating": "Product Rating",
            "color": "Segment",
        },
    )

    fig.write_html(CHART_DIR / "product_segments.html")

    return products, scores, best_k, profile


# --------------------------------------------------
# 5. ANOMALY DETECTION USING ISOLATION FOREST
# --------------------------------------------------

def run_anomaly_detection(products):
    features = get_features(products)
    X = products[features]

    anomaly_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                IsolationForest(
                    n_estimators=200,
                    contamination=0.05,
                    random_state=42,
                ),
            ),
        ]
    )

    predictions = anomaly_pipeline.fit_predict(X)

    # Isolation Forest returns -1 for anomalies and 1
    # for records considered normal.
    products["anomaly_status"] = np.where(
        predictions == -1,
        "Investigate",
        "Typical",
    )

    products["anomaly_score"] = anomaly_pipeline.decision_function(X)

    joblib.dump(
        {
            "pipeline": anomaly_pipeline,
            "features": features,
        },
        MODEL_DIR / "product_anomaly_detector.joblib",
    )

    anomaly_report = products[
        products["anomaly_status"] == "Investigate"
    ].sort_values("anomaly_score")

    anomaly_report.to_csv(
        REPORT_DIR / "products_to_investigate.csv",
        index=False,
    )

    fig = px.scatter(
        products,
        x="actual_price",
        y="discounted_price",
        color="anomaly_status",
        hover_name="product_name",
        hover_data=["rating", "discount_percentage"],
        title="Product Pricing Anomaly Detection",
        labels={
            "actual_price": "Actual Price",
            "discounted_price": "Discounted Price",
            "anomaly_status": "Detection Result",
        },
    )

    fig.write_html(CHART_DIR / "pricing_anomalies.html")

    return products, anomaly_report


# --------------------------------------------------
# 6. SAVE RESULTS AND SUMMARY
# --------------------------------------------------

def main():
    print("\nLoading product data...")
    products = load_products()

    if len(products) < 3:
        raise ValueError(
            "At least 3 distinct products are required for this ML step."
        )

    print(f"Distinct products analysed: {len(products)}")

    print("\nRunning product segmentation...")
    products, scores, best_k, profile = run_segmentation(products)

    print(f"Selected number of clusters: {best_k}")
    print("Silhouette scores:", scores)

    print("\nRunning anomaly detection...")
    products, anomaly_report = run_anomaly_detection(products)

    products.to_csv(
        REPORT_DIR / "product_ml_results.csv",
        index=False,
    )

    summary = {
        "distinct_products_analysed": int(len(products)),
        "selected_clusters": int(best_k),
        "silhouette_scores": {
            str(k): round(float(score), 4)
            for k, score in scores.items()
        },
        "products_flagged_for_investigation": int(
            len(anomaly_report)
        ),
        "anomaly_percentage": round(
            len(anomaly_report) / len(products) * 100, 2
        ),
        "note": (
            "Anomaly flags identify unusual patterns for human "
            "investigation. They do not prove that a product record "
            "is incorrect."
        ),
    }

    with open(REPORT_DIR / "ml_summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=4)

    print("\nML pipeline completed successfully.")
    print(f"Products analysed: {len(products)}")
    print(f"Products flagged: {len(anomaly_report)}")
    print(f"Reports saved in: {REPORT_DIR}")
    print(f"Charts saved in: {CHART_DIR}")
    print(f"Models saved in: {MODEL_DIR}")


if __name__ == "__main__":
    main()
