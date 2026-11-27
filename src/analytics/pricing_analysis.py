
import pandas as pd
import plotly.express as px

from common import (
    load_data,
    prepare_directories,
    save_chart,
    save_table
)

def run():

    print("\nPRICING ANALYTICS")
    print("=" * 45)

    df = load_data()
    prepare_directories()

    # One record per product for pricing analysis
    products = (
        df.groupby("product_id")
        .agg(
            actual_price=("actual_price", "median"),
            discounted_price=("discounted_price", "median"),
            discount_percentage=("discount_percentage", "median"),
            rating=("rating", "mean")
        )
        .reset_index()
    )

    # Calculate actual savings
    products["savings"] = (
        products["actual_price"]
        - products["discounted_price"]
    )

    # Recalculate discount
    products["calculated_discount"] = (
        products["savings"]
        / products["actual_price"].where(
            products["actual_price"] > 0
        )
    ) * 100

    save_table(
        products,
        "product_pricing_analysis.csv"
    )

    # Discount distribution
    fig = px.histogram(
        products.dropna(
            subset=["discount_percentage"]
        ),
        x="discount_percentage",
        nbins=25,
        title="Product Discount Distribution"
    )

    save_chart(
        fig,
        "discount_distribution.html"
    )

    # Price vs rating
    plot_data = products.dropna(
        subset=["discounted_price", "rating"]
    )

    fig = px.scatter(
        plot_data,
        x="discounted_price",
        y="rating",
        title="Product Price vs Rating",
        labels={
            "discounted_price": "Discounted Price (₹)",
            "rating": "Average Rating"
        },
        hover_data=["discount_percentage"]
    )

    save_chart(
        fig,
        "price_vs_rating.html"
    )

    # Discount vs rating
    discount_data = products.dropna(
        subset=["discount_percentage", "rating"]
    )

    fig = px.scatter(
        discount_data,
        x="discount_percentage",
        y="rating",
        title="Discount Percentage vs Product Rating"
    )

    save_chart(
        fig,
        "discount_vs_rating.html"
    )

    print("\nAverage actual price:",
          round(products["actual_price"].mean(), 2))

    print("Average discounted price:",
          round(products["discounted_price"].mean(), 2))

    print("Average savings:",
          round(products["savings"].mean(), 2))

    print(
        "Price-rating correlation:",
        round(
            products[
                ["discounted_price", "rating"]
            ].corr().iloc[0, 1],
            3
        )
    )

if __name__ == "__main__":
    run()