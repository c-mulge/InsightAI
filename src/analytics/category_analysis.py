
import plotly.express as px

from common import (
    load_data,
    prepare_directories,
    save_chart,
    save_table
)

def run():

    print("\nCATEGORY ANALYTICS")
    print("=" * 45)

    df = load_data()
    prepare_directories()

    # Product-level category aggregation
    products = (
        df.groupby("product_id")
        .agg(
            category=("category_level_1", "first"),
            rating=("rating", "mean"),
            price=("discounted_price", "median"),
            discount=("discount_percentage", "mean")
        )
        .reset_index()
    )

    category_stats = (
        products.groupby("category")
        .agg(
            total_products=("product_id", "nunique"),
            average_rating=("rating", "mean"),
            average_price=("price", "mean"),
            average_discount=("discount", "mean")
        )
        .reset_index()
    )

    category_stats = category_stats.dropna(
        subset=["category"]
    )

    category_stats = category_stats.sort_values(
        "total_products",
        ascending=False
    )

    save_table(
        category_stats,
        "category_performance.csv"
    )

    # Top categories
    top_categories = category_stats.head(15)

    fig = px.bar(
        top_categories.sort_values("total_products"),
        x="total_products",
        y="category",
        orientation="h",
        title="Top 15 Product Categories",
        labels={
            "total_products": "Number of Products",
            "category": "Category"
        }
    )

    save_chart(
        fig,
        "category_distribution.html"
    )

    # Category ratings
    rating_categories = (
        category_stats.dropna(
            subset=["average_rating"]
        )
        .sort_values(
            "average_rating",
            ascending=False
        )
        .head(15)
    )

    fig = px.bar(
        rating_categories,
        x="category",
        y="average_rating",
        title="Average Rating by Category"
    )

    fig.update_layout(
        xaxis_tickangle=-45
    )

    save_chart(
        fig,
        "category_ratings.html"
    )

    print("\nTotal categories:", len(category_stats))

    print("\nTop categories:")
    print(top_categories[
        ["category", "total_products", "average_rating"]
    ].to_string(index=False))

if __name__ == "__main__":
    run()