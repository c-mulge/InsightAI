
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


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
# 2. LOAD AND AGGREGATE DATA
# --------------------------------------------------

def load_data():
    df = pd.read_csv(DATA_PATH)

    numeric_columns = [
        "actual_price",
        "discounted_price",
        "discount_percentage",
        "rating",
        "rating_count",
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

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

    # Keep only valid target ratings.
    products = products[
        products["rating"].between(0, 5)
    ].copy()

    # Reduce the effect of highly skewed rating counts.
    products["log_rating_count"] = np.log1p(
        products["rating_count"].clip(lower=0)
    )

    return products


# --------------------------------------------------
# 3. PREPROCESSING PIPELINE
# --------------------------------------------------

def build_preprocessor():
    numeric_features = [
        "actual_price",
        "discounted_price",
        "discount_percentage",
        "log_rating_count",
    ]

    categorical_features = ["category"]

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("category", categorical_pipeline, categorical_features),
        ]
    )

    return preprocessor, numeric_features, categorical_features


# --------------------------------------------------
# 4. EVALUATION METRICS
# --------------------------------------------------

def evaluate_model(y_true, predictions):
    return {
        "MAE": float(mean_absolute_error(y_true, predictions)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, predictions))),
        "R2": float(r2_score(y_true, predictions)),
    }


# --------------------------------------------------
# 5. TRAIN AND COMPARE MODELS
# --------------------------------------------------

def train_and_evaluate(products):
    feature_columns = [
        "actual_price",
        "discounted_price",
        "discount_percentage",
        "log_rating_count",
        "category",
    ]

    X = products[feature_columns]
    y = products["rating"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
    )

    preprocessor, numeric_features, categorical_features = (
        build_preprocessor()
    )

    # Baseline: always predict the average training rating.
    baseline = DummyRegressor(strategy="mean")
    baseline.fit(X_train, y_train)

    baseline_predictions = baseline.predict(X_test)
    baseline_metrics = evaluate_model(
        y_test,
        baseline_predictions,
    )

    # Random Forest model.
    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                RandomForestRegressor(
                    n_estimators=500,
                    min_samples_leaf=4,
                    max_features=0.8,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )

    print("\nTraining Random Forest...")
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    # Ratings cannot be below 0 or above 5.
    predictions = np.clip(predictions, 0, 5)

    model_metrics = evaluate_model(y_test, predictions)

    # Five-fold cross-validation on training data.
    print("Running 5-fold cross-validation...")

    cv_scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=5,
        scoring="neg_mean_absolute_error",
        n_jobs=1,
    )

    cv_mae = -cv_scores

    baseline_mae = baseline_metrics["MAE"]
    model_mae = model_metrics["MAE"]

    improvement = (
        (baseline_mae - model_mae) / baseline_mae * 100
        if baseline_mae > 0
        else 0
    )

    beats_baseline = model_mae < baseline_mae
    positive_r2 = model_metrics["R2"] > 0

    if beats_baseline and positive_r2:
        assessment = (
            "The model shows predictive signal on this test split. "
            "Further validation is required before real-world use."
        )
    else:
        assessment = (
            "The model has not demonstrated sufficient improvement "
            "over the baseline. Do not rely on its predictions."
        )

    metrics = {
        "products_used": int(len(products)),
        "training_records": int(len(X_train)),
        "testing_records": int(len(X_test)),
        "baseline": baseline_metrics,
        "random_forest": model_metrics,
        "baseline_mae": round(baseline_mae, 4),
        "mae_improvement_percentage": round(improvement, 2),
        "cross_validation_mae_mean": round(float(cv_mae.mean()), 4),
        "cross_validation_mae_std": round(float(cv_mae.std()), 4),
        "beats_baseline_mae": bool(beats_baseline),
        "positive_r2": bool(positive_r2),
        "assessment": assessment,
        "target": "Product rating",
        "features": feature_columns,
    }

    # Save trained model.
    joblib.dump(
        {
            "pipeline": model,
            "features": feature_columns,
            "target": "rating",
        },
        MODEL_DIR / "rating_prediction_model.joblib",
    )

    # Save test-set predictions.
    prediction_results = X_test.copy()
    prediction_results.insert(
        0,
        "product_id",
        products.loc[X_test.index, "product_id"],
    )
    prediction_results.insert(
        1,
        "product_name",
        products.loc[X_test.index, "product_name"],
    )
    prediction_results["actual_rating"] = y_test
    prediction_results["predicted_rating"] = predictions
    prediction_results["absolute_error"] = np.abs(
        y_test.to_numpy() - predictions
    )

    prediction_results.to_csv(
        REPORT_DIR / "rating_predictions.csv",
        index=False,
    )

    # Feature importance from the fitted Random Forest.
    fitted_preprocessor = model.named_steps["preprocessor"]
    fitted_regressor = model.named_steps["regressor"]

    feature_names = fitted_preprocessor.get_feature_names_out()

    importance = pd.DataFrame({
        "feature": feature_names,
        "importance": fitted_regressor.feature_importances_,
    })

    importance = importance.sort_values(
        "importance",
        ascending=False,
    )

    importance.to_csv(
        REPORT_DIR / "rating_feature_importance.csv",
        index=False,
    )

    return (
        model,
        y_test,
        predictions,
        baseline_predictions,
        metrics,
        importance,
        prediction_results,
    )


# --------------------------------------------------
# 6. VISUALIZATIONS
# --------------------------------------------------

def create_charts(
    y_test,
    predictions,
    baseline_predictions,
    metrics,
    importance,
):
    comparison = pd.DataFrame({
        "Model": ["Average Rating Baseline", "Random Forest"],
        "MAE": [
            metrics["baseline"]["MAE"],
            metrics["random_forest"]["MAE"],
        ],
        "RMSE": [
            metrics["baseline"]["RMSE"],
            metrics["random_forest"]["RMSE"],
        ],
    })

    fig = px.bar(
        comparison,
        x="Model",
        y="MAE",
        color="Model",
        text="MAE",
        title="Model Comparison: Mean Absolute Error",
    )

    fig.write_html(
        CHART_DIR / "rating_model_comparison.html"
    )

    actual_vs_predicted = pd.DataFrame({
        "Actual Rating": y_test.to_numpy(),
        "Predicted Rating": predictions,
    })

    fig = px.scatter(
        actual_vs_predicted,
        x="Actual Rating",
        y="Predicted Rating",
        title="Actual vs Predicted Product Ratings",
        opacity=0.7,
    )

    fig.write_html(
        CHART_DIR / "actual_vs_predicted_rating.html"
    )

    top_features = importance.head(15).sort_values(
        "importance",
        ascending=True,
    )

    fig = px.bar(
        top_features,
        x="importance",
        y="feature",
        orientation="h",
        title="Top Features Influencing Rating Predictions",
    )

    fig.write_html(
        CHART_DIR / "rating_feature_importance.html"
    )


# --------------------------------------------------
# 7. MAIN
# --------------------------------------------------

def main():
    print("\nLoading product data...")
    products = load_data()

    print(f"Valid products available: {len(products)}")

    if len(products) < 50:
        raise ValueError(
            "Not enough valid product records for this experiment."
        )

    (
        model,
        y_test,
        predictions,
        baseline_predictions,
        metrics,
        importance,
        prediction_results,
    ) = train_and_evaluate(products)

    create_charts(
        y_test,
        predictions,
        baseline_predictions,
        metrics,
        importance,
    )

    with open(
        REPORT_DIR / "rating_model_metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(metrics, file, indent=4)

    print("\n========== MODEL EVALUATION ==========")

    print("\nBaseline:")
    print(metrics["baseline"])

    print("\nRandom Forest:")
    print(metrics["random_forest"])

    print("\nCross-validation MAE:")
    print(metrics["cross_validation_mae_mean"])

    print("\nMAE improvement over baseline:")
    print(f'{metrics["mae_improvement_percentage"]}%')

    print("\nAssessment:")
    print(metrics["assessment"])

    print("\nTop 10 important features:")
    print(importance.head(10).to_string(index=False))

    print("\nRating prediction completed.")
    print("Model saved in:", MODEL_DIR)
    print("Reports saved in:", REPORT_DIR)
    print("Charts saved in:", CHART_DIR)


if __name__ == "__main__":
    main()
