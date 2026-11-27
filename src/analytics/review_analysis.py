
import re
from collections import Counter

import pandas as pd
import plotly.express as px

from common import (
    load_data,
    prepare_directories,
    save_chart,
    save_table
)

def run():

    print("\nCUSTOMER REVIEW ANALYTICS")
    print("=" * 45)

    df = load_data()
    prepare_directories()

    reviews = df[
        ["product_id", "review_title", "review_content"]
    ].copy()

    reviews["review_title"] = (
        reviews["review_title"].fillna("").astype(str)
    )

    reviews["review_content"] = (
        reviews["review_content"].fillna("").astype(str)
    )

    reviews["review_length"] = (
        reviews["review_content"].str.len()
    )

    reviews["has_review"] = (
        reviews["review_content"].str.strip() != ""
    )

    # Review summary
    summary = pd.DataFrame({
        "metric": [
            "Total records",
            "Records with review text",
            "Records without review text",
            "Average review length",
            "Median review length"
        ],
        "value": [
            len(reviews),
            int(reviews["has_review"].sum()),
            int((~reviews["has_review"]).sum()),
            round(reviews["review_length"].mean(), 2),
            round(reviews["review_length"].median(), 2)
        ]
    })

    save_table(
        summary,
        "review_summary.csv"
    )

    # Review length distribution
    fig = px.histogram(
        reviews,
        x="review_length",
        nbins=30,
        title="Customer Review Length Distribution"
    )

    save_chart(
        fig,
        "review_length_distribution.html"
    )

    # Word frequency analysis
    stopwords = {
        "the", "is", "and", "a", "to", "it", "of",
        "for", "this", "with", "in", "on", "was",
        "very", "good", "product", "i", "my", "as",
        "are", "but", "have", "has", "be", "not",
        "at", "you", "that", "so", "from"
    }

    text = " ".join(
        reviews["review_content"].tolist()
    ).lower()

    words = re.findall(r"\b[a-z]{3,}\b", text)

    filtered_words = [
        word for word in words
        if word not in stopwords
    ]

    word_counts = Counter(filtered_words)

    word_df = pd.DataFrame(
        word_counts.most_common(20),
        columns=["word", "frequency"]
    )

    save_table(
        word_df,
        "frequent_review_words.csv"
    )

    fig = px.bar(
        word_df.sort_values("frequency"),
        x="frequency",
        y="word",
        orientation="h",
        title="Most Frequently Used Review Words"
    )

    save_chart(
        fig,
        "review_word_frequency.html"
    )

    print("\nReview records:", len(reviews))

    print("Records with review text:",
          int(reviews["has_review"].sum()))

    print("\nMost frequent words:")
    print(word_df.head(10).to_string(index=False))

if __name__ == "__main__":
    run()