
import json
import pandas as pd
import numpy as np

from pathlib import Path


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "processed" / "products_cleaned.csv"

OUTPUT_DIR = ROOT / "reports" / "ai_insights"

JSON_PATH = OUTPUT_DIR / "insights.json"

REPORT_PATH = OUTPUT_DIR / "insights_report.md"


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Cleaned dataset not found. Run the cleaning pipeline first."
        )

    df = pd.read_csv(DATA_PATH)

    numeric_columns = [
        "actual_price",
        "discounted_price",
        "discount_percentage",
        "rating",
        "rating_count"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    return df


# --------------------------------------------------
# PRODUCT LEVEL DATA
# --------------------------------------------------

def aggregate_products(df):

    products = (
        df.groupby("product_id")
        .agg(
            product_name=("product_name", "first"),
            category=("category_level_1", "first"),
            rating=("rating", "mean"),
            rating_count=("rating_count", "max"),
            actual_price=("actual_price", "median"),
            discounted_price=("discounted_price", "median"),
            discount=("discount_percentage", "median")
        )
        .reset_index()
    )

    products["savings"] = (
        products["actual_price"]
        - products["discounted_price"]
    )

    return products


# --------------------------------------------------
# INSIGHT STORAGE
# --------------------------------------------------

def add_insight(
    insights,
    category,
    title,
    description,
    evidence,
    recommendation
):

    insights.append({

        "category": category,

        "title": title,

        "description": description,

        "evidence": evidence,

        "recommendation": recommendation

    })


# --------------------------------------------------
# PRODUCT INSIGHTS
# --------------------------------------------------

def product_insights(products, insights):

    print("\nGenerating product insights...")

    valid = products.dropna(
        subset=["rating"]
    )

    if valid.empty:
        return

    # Overall rating
    average_rating = valid["rating"].mean()

    add_insight(
        insights,
        "Product Analytics",
        "Overall product rating",
        f"The average rating across {len(valid)} products with available ratings is {average_rating:.2f} out of 5.",
        {
            "average_rating": round(average_rating, 2),
            "rated_products": int(len(valid))
        },
        "Use this as a baseline when comparing product categories."
    )

    # Highly rated products
    top = valid[
        (valid["rating"] >= 4.5)
        & (valid["rating_count"] >= 100)
    ].sort_values(
        ["rating", "rating_count"],
        ascending=False
    ).head(5)

    if not top.empty:

        names = top["product_name"].head(3).tolist()

        add_insight(
            insights,
            "Product Analytics",
            "Highly rated products",
            f"{len(top)} products meet the criteria of at least 4.5 average rating and 100 ratings. Examples include: {', '.join(names)}.",
            {
                "minimum_rating": 4.5,
                "minimum_rating_count": 100,
                "qualifying_products": int(len(top))
            },
            "Investigate the features and customer feedback of these products."
        )

    # Most reviewed products
    reviewed = valid.dropna(
        subset=["rating_count"]
    ).sort_values(
        "rating_count",
        ascending=False
    ).head(5)

    if not reviewed.empty:

        first = reviewed.iloc[0]

        add_insight(
            insights,
            "Product Analytics",
            "Highest rating count",
            f"{first['product_name']} has the highest rating count among the products in the dataset: {first['rating_count']:,.0f}.",
            {
                "product_id": str(first["product_id"]),
                "rating_count": int(first["rating_count"])
            },
            "Investigate the customer feedback associated with this product."
        )


# --------------------------------------------------
# CATEGORY INSIGHTS
# --------------------------------------------------

def category_insights(products, insights):

    print("\nGenerating category insights...")

    category_data = (
        products.dropna(subset=["category"])
        .groupby("category")
        .agg(
            product_count=("product_id", "nunique"),
            average_rating=("rating", "mean"),
            median_price=("discounted_price", "median")
        )
        .reset_index()
    )

    # Avoid conclusions based on very small categories
    eligible = category_data[
        (category_data["product_count"] >= 5)
        & category_data["average_rating"].notna()
    ]

    if eligible.empty:
        return

    highest = eligible.loc[
        eligible["average_rating"].idxmax()
    ]

    lowest = eligible.loc[
        eligible["average_rating"].idxmin()
    ]

    add_insight(
        insights,
        "Category Analytics",
        "Highest-rated category",
        f"{highest['category']} has the highest average product rating among categories containing at least five products: {highest['average_rating']:.2f}/5.",
        {
            "category": str(highest["category"]),
            "average_rating": round(float(highest["average_rating"]), 2),
            "product_count": int(highest["product_count"])
        },
        "Investigate this category's products and customer reviews."
    )

    add_insight(
        insights,
        "Category Analytics",
        "Lowest-rated category",
        f"{lowest['category']} has the lowest average product rating among categories containing at least five products: {lowest['average_rating']:.2f}/5.",
        {
            "category": str(lowest["category"]),
            "average_rating": round(float(lowest["average_rating"]), 2),
            "product_count": int(lowest["product_count"])
        },
        "Review individual product ratings and customer complaints in this category."
    )

    largest = category_data.loc[
        category_data["product_count"].idxmax()
    ]

    add_insight(
        insights,
        "Category Analytics",
        "Largest category by product coverage",
        f"{largest['category']} contains {int(largest['product_count'])} distinct products in this dataset.",
        {
            "category": str(largest["category"]),
            "product_count": int(largest["product_count"])
        },
        "Use this category as a starting point for deeper product-level analysis."
    )


# --------------------------------------------------
# PRICING INSIGHTS
# --------------------------------------------------

def pricing_insights(products, insights):

    print("\nGenerating pricing insights...")

    valid = products.dropna(
        subset=["actual_price", "discounted_price"]
    )

    valid = valid[
        (valid["actual_price"] > 0)
        & (valid["discounted_price"] >= 0)
    ].copy()

    if valid.empty:
        return

    valid["calculated_discount"] = (
        (
            valid["actual_price"]
            - valid["discounted_price"]
        ) / valid["actual_price"]
    ) * 100

    average_discount = valid[
        "calculated_discount"
    ].mean()

    average_savings = (
        valid["actual_price"]
        - valid["discounted_price"]
    ).mean()

    add_insight(
        insights,
        "Pricing Analytics",
        "Average product discount",
        f"The average calculated discount across {len(valid)} products is {average_discount:.2f}%.",
        {
            "average_discount": round(float(average_discount), 2),
            "average_savings": round(float(average_savings), 2),
            "products_analyzed": int(len(valid))
        },
        "Compare discount levels across categories before making pricing decisions."
    )

    # Discount vs rating relationship
    correlation_data = products.dropna(
        subset=["discount", "rating"]
    )

    if len(correlation_data) >= 10:

        corr = correlation_data[
            ["discount", "rating"]
        ].corr().iloc[0, 1]

        if pd.notna(corr):

            if corr > 0.3:
                relationship = "positive"
            elif corr < -0.3:
                relationship = "negative"
            else:
                relationship = "weak"

            add_insight(
                insights,
                "Pricing Analytics",
                "Discount and rating relationship",
                f"The Pearson correlation between listed discount percentage and average product rating is {corr:.3f}, indicating a {relationship} linear relationship.",
                {
                    "correlation": round(float(corr), 3),
                    "sample_size": int(len(correlation_data))
                },
                "Investigate this relationship further. Correlation does not establish that discounts cause higher or lower ratings."
            )

    # Price comparison
    add_insight(
        insights,
        "Pricing Analytics",
        "Price comparison",
        f"The median discounted product price is ₹{valid['discounted_price'].median():,.2f}, compared with a median original price of ₹{valid['actual_price'].median():,.2f}.",
        {
            "median_discounted_price": round(float(valid["discounted_price"].median()), 2),
            "median_actual_price": round(float(valid["actual_price"].median()), 2)
        },
        "Explore pricing distributions by product category."
    )


# --------------------------------------------------
# ANOMALY INSIGHTS
# --------------------------------------------------

def anomaly_insights(products, insights):

    print("\nDetecting unusual values...")

    prices = products[
        "discounted_price"
    ].dropna()

    if len(prices) < 10:
        return

    q1 = prices.quantile(0.25)
    q3 = prices.quantile(0.75)

    iqr = q3 - q1

    upper_limit = q3 + (1.5 * iqr)
    lower_limit = max(0, q1 - (1.5 * iqr))

    anomalies = products[
        (products["discounted_price"] > upper_limit)
        | (products["discounted_price"] < lower_limit)
    ].dropna(subset=["discounted_price"])

    add_insight(
        insights,
        "Anomaly Detection",
        "Unusual product prices",
        f"{len(anomalies)} products fall outside the IQR price boundaries. These are statistical outliers, not necessarily incorrect prices.",
        {
            "outlier_count": int(len(anomalies)),
            "lower_boundary": round(float(lower_limit), 2),
            "upper_boundary": round(float(upper_limit), 2),
            "method": "Interquartile Range"
        },
        "Inspect these products individually to distinguish premium products from possible pricing errors."
    )


# --------------------------------------------------
# DATA QUALITY INSIGHTS
# --------------------------------------------------

def quality_insights(df, products, insights):

    print("\nGenerating data quality insights...")

    missing = int(df.isna().sum().sum())

    repeated = int(
        df["product_id"].duplicated().sum()
    )

    add_insight(
        insights,
        "Data Quality",
        "Missing information",
        f"The cleaned dataset contains {missing} missing field values across {len(df)} records and {len(df.columns)} columns.",
        {
            "missing_cells": missing,
            "records": int(len(df)),
            "columns": int(len(df.columns))
        },
        "Review missing values in important analytical fields before using the data for modelling."
    )

    add_insight(
        insights,
        "Data Quality",
        "Repeated product records",
        f"{repeated} records share product IDs with earlier records. These are retained because repeated IDs do not automatically mean duplicate observations.",
        {
            "records": int(len(df)),
            "repeated_product_id_records": repeated,
            "unique_products": int(products["product_id"].nunique())
        },
        "Use product-level aggregation for product comparisons and preserve row-level records for review analysis."
    )


# --------------------------------------------------
# REPORT GENERATION
# --------------------------------------------------

def save_reports(insights):

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    report = {
        "project": "InsightAI",
        "dataset": "Amazon Product Reviews and Pricing",
        "insight_count": len(insights),
        "insights": insights
    }

    with open(
        JSON_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    # Markdown report
    lines = [
        "# InsightAI - Automated Analytics Report",
        "",
        f"Total insights generated: {len(insights)}",
        "",
        "---",
        ""
    ]

    for index, insight in enumerate(insights, 1):

        lines.extend([
            f"## {index}. {insight['title']}",
            "",
            f"**Category:** {insight['category']}",
            "",
            insight["description"],
            "",
            "**Evidence:**",
            "",
            "```json",
            json.dumps(
                insight["evidence"],
                indent=2,
                ensure_ascii=False
            ),
            "```",
            "",
            f"**Recommended investigation:** {insight['recommendation']}",
            "",
            "---",
            ""
        ])

    REPORT_PATH.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )

    print("\nReports generated successfully!")
    print("JSON:", JSON_PATH)
    print("Markdown:", REPORT_PATH)


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 55)
    print("INSIGHTAI - AUTOMATED INSIGHT GENERATOR")
    print("=" * 55)

    df = load_data()

    products = aggregate_products(df)

    insights = []

    product_insights(products, insights)

    category_insights(products, insights)

    pricing_insights(products, insights)

    anomaly_insights(products, insights)

    quality_insights(df, products, insights)

    save_reports(insights)

    print("\n" + "=" * 55)
    print("INSIGHT GENERATION COMPLETED")
    print("=" * 55)

    print("Total insights:", len(insights))

    for index, item in enumerate(insights, 1):

        print(f"\n{index}. {item['title']}")
        print(item["description"])


if __name__ == "__main__":
    main()
