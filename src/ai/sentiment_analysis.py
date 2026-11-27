
from pathlib import Path
import json
import re

import pandas as pd
import plotly.express as px
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "processed" / "products_cleaned.csv"
REPORT_DIR = ROOT / "reports" / "nlp"
CHART_DIR = ROOT / "assets" / "charts"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. LOAD REVIEW DATA
# --------------------------------------------------

def load_reviews():
    df = pd.read_csv(DATA_PATH)

    required_columns = [
        "product_id",
        "product_name",
        "review_title",
        "review_content",
    ]

    missing = [col for col in required_columns if col not in df.columns]

    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df["review_title"] = df["review_title"].fillna("").astype(str)
    df["review_content"] = df["review_content"].fillna("").astype(str)

    # Remove common missing-value placeholders.
    placeholders = {"nan", "none", "null"}

    def clean_text(value):
        value = value.strip()

        if value.lower() in placeholders:
            return ""

        value = re.sub(r"https?://\S+", " ", value)
        value = re.sub(r"\s+", " ", value)

        return value.strip()

    df["review_title"] = df["review_title"].apply(clean_text)
    df["review_content"] = df["review_content"].apply(clean_text)

    # The source fields can contain multiple reviews joined
    # together. We analyse each combined record as one text.
    df["combined_review_text"] = (
        df["review_title"] + ". " + df["review_content"]
    ).str.strip()

    df = df[
        df["combined_review_text"].str.len() > 0
    ].copy()

    return df


# --------------------------------------------------
# 3. SENTIMENT ANALYSIS
# --------------------------------------------------

def classify_sentiment(score):
    if score >= 0.05:
        return "Positive"
    elif score <= -0.05:
        return "Negative"
    return "Neutral"


def analyse_sentiment(df):
    analyzer = SentimentIntensityAnalyzer()

    print("\nCalculating sentiment scores...")

    scores = df["combined_review_text"].apply(
        analyzer.polarity_scores
    )

    df["positive_score"] = scores.apply(
        lambda x: x["pos"]
    )

    df["negative_score"] = scores.apply(
        lambda x: x["neg"]
    )

    df["neutral_score"] = scores.apply(
        lambda x: x["neu"]
    )

    df["compound_score"] = scores.apply(
        lambda x: x["compound"]
    )

    df["sentiment"] = df["compound_score"].apply(
        classify_sentiment
    )

    return df


# --------------------------------------------------
# 4. PRODUCT-LEVEL SENTIMENT SUMMARY
# --------------------------------------------------

def create_product_summary(df):
    summary = (
        df.groupby(
            ["product_id", "product_name"],
            dropna=False
        )
        .agg(
            analysed_text_records=("sentiment", "count"),
            average_compound_score=("compound_score", "mean"),
            positive_records=(
                "sentiment",
                lambda x: (x == "Positive").sum()
            ),
            negative_records=(
                "sentiment",
                lambda x: (x == "Negative").sum()
            ),
            neutral_records=(
                "sentiment",
                lambda x: (x == "Neutral").sum()
            ),
        )
        .reset_index()
    )

    summary["overall_sentiment"] = (
        summary["average_compound_score"].apply(
            classify_sentiment
        )
    )

    summary["average_compound_score"] = (
        summary["average_compound_score"].round(4)
    )

    return summary


# --------------------------------------------------
# 5. SENTIMENT DISTRIBUTION
# --------------------------------------------------

def create_distribution(df):
    distribution = (
        df["sentiment"]
        .value_counts()
        .reindex(
            ["Positive", "Neutral", "Negative"],
            fill_value=0
        )
        .rename_axis("sentiment")
        .reset_index(name="record_count")
    )

    distribution["percentage"] = (
        distribution["record_count"]
        / len(df) * 100
    ).round(2)

    distribution.to_csv(
        REPORT_DIR / "sentiment_distribution.csv",
        index=False,
    )

    return distribution


# --------------------------------------------------
# 6. VISUALIZATIONS
# --------------------------------------------------

def create_charts(distribution, products):
    fig = px.bar(
        distribution,
        x="sentiment",
        y="record_count",
        color="sentiment",
        text="record_count",
        title="Review Text Sentiment Distribution",
        labels={
            "sentiment": "Sentiment",
            "record_count": "Number of Text Records",
        },
    )

    fig.write_html(
        CHART_DIR / "sentiment_distribution.html"
    )

    product_counts = (
        products["overall_sentiment"]
        .value_counts()
        .reindex(
            ["Positive", "Neutral", "Negative"],
            fill_value=0
        )
        .rename_axis("sentiment")
        .reset_index(name="product_count")
    )

    fig = px.bar(
        product_counts,
        x="sentiment",
        y="product_count",
        color="sentiment",
        text="product_count",
        title="Product-Level Overall Sentiment",
        labels={
            "sentiment": "Overall Sentiment",
            "product_count": "Number of Products",
        },
    )

    fig.write_html(
        CHART_DIR / "product_sentiment.html"
    )


# --------------------------------------------------
# 7. SAVE RESULTS
# --------------------------------------------------

def main():
    print("\nLoading review text...")
    df = load_reviews()

    if df.empty:
        raise ValueError("No usable review text was found.")

    print(f"Text records analysed: {len(df)}")

    df = analyse_sentiment(df)

    products = create_product_summary(df)
    distribution = create_distribution(df)

    df.to_csv(
        REPORT_DIR / "review_sentiment_records.csv",
        index=False,
    )

    products.to_csv(
        REPORT_DIR / "product_sentiment_summary.csv",
        index=False,
    )

    create_charts(distribution, products)

    summary = {
        "text_records_analysed": int(len(df)),
        "distinct_products_analysed": int(
            df["product_id"].nunique()
        ),
        "sentiment_distribution": {
            row["sentiment"]: {
                "count": int(row["record_count"]),
                "percentage": float(row["percentage"]),
            }
            for _, row in distribution.iterrows()
        },
        "method": "VADER lexicon-based sentiment analysis",
        "limitation": (
            "Some source fields contain multiple reviews joined "
            "together. Each combined text record is analysed as "
            "one unit, not as individual customer reviews. "
            "Sentiment estimates are not ground-truth labels."
        ),
    }

    with open(
        REPORT_DIR / "sentiment_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nSentiment analysis completed.")
    print("\nSentiment distribution:")
    print(distribution.to_string(index=False))

    print("\nFiles saved in:", REPORT_DIR)
    print("Charts saved in:", CHART_DIR)


if __name__ == "__main__":
    main()
