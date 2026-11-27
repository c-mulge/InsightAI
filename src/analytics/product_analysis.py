
import plotly.express as px

from common import (
    load_data,
    prepare_directories,
    save_chart,
    save_table
)

def run():

    print("\nPRODUCT ANALYTICS")
    print("=" * 45)

    df = load_data()
    prepare_directories()

    # Aggregate repeated product records
    products = (
        df.groupby("product_id")
        .agg(
            product_name=("product_name", "first"),
            category=("category_level_1", "first"),
            average_rating=("rating", "mean"),
            rating_count=("rating_count", "max"),
            average_price=("discounted_price", "median"),
            average_discount=("discount_percentage", "mean")
        )
        .reset_index()
    )

    # Top-rated products with at least 100 ratings
    top_products = (
        products[
            (products["rating_count"] >= 100)
            & products["average_rating"].notna()
        ]
        .sort_values(
            ["average_rating", "rating_count"],
            ascending=[False, False]
        )
        .head(15)
    )

    save_table(
        top_products,
        "top_rated_products.csv"
    )

    # Most reviewed products
    popular_products = (
        products.sort_values(
            "rating_count",
            ascending=False
        )
        .head(15)
    )

    save_table(
        popular_products,
        "most_reviewed_products.csv"
    )

    # Rating distribution
    rating_data = products[
        "average_rating"
    ].dropna()

    fig = px.histogram(
        rating_data,
        x="average_rating",
        nbins=20,
        title="Product Rating Distribution",
        labels={"average_rating": "Average Product Rating"}
    )

    save_chart(
        fig,
        "product_rating_distribution.html"
    )

    # Top-rated chart
    fig = px.bar(
        top_products.sort_values("average_rating"),
        x="average_rating",
        y="product_name",
        orientation="h",
        title="Top Rated Products",
        hover_data=["rating_count"]
    )

    save_chart(
        fig,
        "top_rated_products.html"
    )

    print("\nUnique products:", len(products))
    print("Average rating:", round(
        products["average_rating"].mean(), 2
    ))

if __name__ == "__main__":
    run()