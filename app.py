
from pathlib import Path
import json

import pandas as pd
import plotly.express as px
import streamlit as st


# ==================================================
# 1. CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "data" / "processed" / "products_cleaned.csv"
REPORTS = ROOT / "reports"
CHARTS = ROOT / "assets" / "charts"

st.set_page_config(
    page_title="InsightAI | Analytics Platform",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==================================================
# 2. DATA LOADING
# ==================================================

@st.cache_data
def load_csv(path):
    if path.exists():
        return pd.read_csv(path)
    return pd.DataFrame()


@st.cache_data
def load_json(path):
    if path.exists():
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    return None


@st.cache_data
def load_markdown(path):
    if path.exists():
        return path.read_text(encoding="utf-8")
    return None


products = load_csv(DATA_PATH)

if products.empty:
    st.warning("No dataset is currently available.")

    uploaded_file = st.file_uploader(
        "Upload the cleaned Amazon products CSV",
        type=["csv"],
        help="Upload products_cleaned.csv to explore the dashboard."
    )

    if uploaded_file is None:
        st.info("Please upload the cleaned dataset to get started.")
        st.stop()

    products = pd.read_csv(uploaded_file)

    st.success("Dataset uploaded successfully!")


# Convert numeric fields safely.
numeric_columns = [
    "actual_price",
    "discounted_price",
    "discount_percentage",
    "rating",
    "rating_count",
]

for column in numeric_columns:
    if column in products.columns:
        products[column] = pd.to_numeric(
            products[column], errors="coerce"
        )


# Load generated ML and NLP results.
ml_results = load_csv(
    REPORTS / "ml" / "product_ml_results.csv"
)

sentiment = load_csv(
    REPORTS / "nlp" / "product_sentiment_summary.csv"
)

rating_predictions = load_csv(
    REPORTS / "ml" / "rating_predictions.csv"
)

metrics = load_json(
    REPORTS / "ml" / "rating_model_metrics.json"
)

insights_markdown = load_markdown(
    REPORTS / "ai_insights" / "insights_report.md"
)

sentiment_distribution = load_csv(
    REPORTS / "nlp" / "sentiment_distribution.csv"
)


# ==================================================
# 3. HELPER FUNCTIONS
# ==================================================

def money(value):
    if pd.isna(value):
        return "N/A"
    return f"₹{value:,.2f}"


def show_missing_artifact(message):
    st.warning(message)


def safe_metric_value(value, digits=2):
    if pd.isna(value):
        return "N/A"
    return f"{value:,.{digits}f}"


# Product-level aggregation for dashboard analytics.
product_data = (
    products.groupby("product_id", dropna=False)
    .agg(
        product_name=("product_name", "first"),
        category=(
            "category_level_1",
            "first"
        ) if "category_level_1" in products.columns
        else ("category", "first"),
        actual_price=("actual_price", "median"),
        discounted_price=("discounted_price", "median"),
        discount_percentage=("discount_percentage", "median"),
        rating=("rating", "mean"),
        rating_count=("rating_count", "max"),
    )
    .reset_index()
)

# Add ML results where available.
if not ml_results.empty and "product_id" in ml_results.columns:
    ml_columns = [
        col for col in [
            "product_id",
            "product_segment",
            "anomaly_status",
            "anomaly_score",
        ]
        if col in ml_results.columns
    ]

    product_data = product_data.merge(
        ml_results[ml_columns].drop_duplicates("product_id"),
        on="product_id",
        how="left",
    )

# Add sentiment results where available.
if not sentiment.empty and "product_id" in sentiment.columns:
    sentiment_columns = [
        col for col in [
            "product_id",
            "overall_sentiment",
            "average_compound_score",
            "analysed_text_records",
        ]
        if col in sentiment.columns
    ]

    product_data = product_data.merge(
        sentiment[sentiment_columns].drop_duplicates("product_id"),
        on="product_id",
        how="left",
    )


# ==================================================
# 4. SIDEBAR NAVIGATION
# ==================================================

st.sidebar.title("InsightAI")
st.sidebar.caption("Intelligent Analytics Platform")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard Overview",
        "Product Analytics",
        "Category Analytics",
        "Pricing Analytics",
        "Sentiment Analysis",
        "Machine Learning",
        "AI Insights",
        "Data Explorer",
    ],
)

st.sidebar.divider()
st.sidebar.caption("Powered by Python, Machine Learning and NLP")


# ==================================================
# 5. DASHBOARD OVERVIEW
# ==================================================

if page == "Dashboard Overview":

    st.title("📊 Dashboard Overview")
    st.caption("A unified view of Amazon product data and analytics.")

    total_products = product_data["product_id"].nunique()

    average_rating = product_data["rating"].mean()

    average_discount = product_data[
        "discount_percentage"
    ].mean()

    average_price = product_data[
        "discounted_price"
    ].mean()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Products Analysed",
        f"{total_products:,}",
    )

    col2.metric(
        "Average Rating",
        safe_metric_value(average_rating),
    )

    col3.metric(
        "Average Discount",
        f"{safe_metric_value(average_discount)}%",
    )

    col4.metric(
        "Average Selling Price",
        money(average_price),
    )

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Product Rating Distribution")

        rating_data = product_data.dropna(subset=["rating"])

        fig = px.histogram(
            rating_data,
            x="rating",
            nbins=20,
            title="Distribution of Product Ratings",
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Top Product Categories")

        category_counts = (
            product_data["category"]
            .fillna("Unknown")
            .value_counts()
            .head(10)
            .reset_index()
        )

        category_counts.columns = ["Category", "Products"]

        fig = px.bar(
            category_counts,
            x="Products",
            y="Category",
            orientation="h",
            title="Top 10 Categories by Product Count",
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Product Pricing Overview")

    pricing = product_data.dropna(
        subset=["actual_price", "discounted_price"]
    )

    fig = px.scatter(
        pricing,
        x="actual_price",
        y="discounted_price",
        color="category",
        hover_name="product_name",
        title="Actual Price vs Discounted Price",
    )

    st.plotly_chart(fig, use_container_width=True)


# ==================================================
# 6. PRODUCT ANALYTICS
# ==================================================

elif page == "Product Analytics":

    st.title("📦 Product Analytics")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Highest Rated Products")

        top_rated = (
            product_data.dropna(subset=["rating"])
            .sort_values(
                ["rating", "rating_count"],
                ascending=[False, False],
            )
            .head(15)
        )

        st.dataframe(
            top_rated[
                [
                    "product_name",
                    "category",
                    "rating",
                    "rating_count",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    with col2:
        st.subheader("Most Rated Products")

        most_rated = product_data.nlargest(
            15, "rating_count"
        )

        st.dataframe(
            most_rated[
                [
                    "product_name",
                    "category",
                    "rating_count",
                    "rating",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )

    st.subheader("Product Rating Distribution")

    fig = px.histogram(
        product_data,
        x="rating",
        color="category",
        nbins=20,
    )

    st.plotly_chart(fig, use_container_width=True)


# ==================================================
# 7. CATEGORY ANALYTICS
# ==================================================

elif page == "Category Analytics":

    st.title("🗂️ Category Analytics")

    category_summary = (
        product_data.groupby("category", dropna=False)
        .agg(
            product_count=("product_id", "nunique"),
            average_rating=("rating", "mean"),
            average_price=("discounted_price", "mean"),
            average_discount=("discount_percentage", "mean"),
        )
        .reset_index()
        .sort_values("product_count", ascending=False)
    )

    category_summary["category"] = (
        category_summary["category"].fillna("Unknown")
    )

    left, right = st.columns(2)

    with left:
        fig = px.bar(
            category_summary.head(15),
            x="product_count",
            y="category",
            orientation="h",
            title="Products by Category",
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:
        fig = px.bar(
            category_summary.dropna(
                subset=["average_rating"]
            ).sort_values("average_rating", ascending=False).head(15),
            x="average_rating",
            y="category",
            orientation="h",
            title="Average Rating by Category",
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Category Performance Table")

    st.dataframe(
        category_summary.round(2),
        use_container_width=True,
        hide_index=True,
    )


# ==================================================
# 8. PRICING ANALYTICS
# ==================================================

elif page == "Pricing Analytics":

    st.title("💰 Pricing Analytics")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Average Actual Price",
        money(product_data["actual_price"].mean()),
    )

    col2.metric(
        "Average Discounted Price",
        money(product_data["discounted_price"].mean()),
    )

    col3.metric(
        "Average Discount",
        f"{safe_metric_value(product_data['discount_percentage'].mean())}%",
    )

    st.divider()

    fig = px.histogram(
        product_data,
        x="discount_percentage",
        nbins=25,
        title="Discount Percentage Distribution",
    )

    st.plotly_chart(fig, use_container_width=True)

    fig = px.scatter(
        product_data,
        x="discount_percentage",
        y="rating",
        size=product_data["rating_count"].fillna(0).clip(lower=1),
        hover_name="product_name",
        title="Discount vs Product Rating",
    )

    st.plotly_chart(fig, use_container_width=True)

    pricing_table = product_data[
        [
            "product_name",
            "actual_price",
            "discounted_price",
            "discount_percentage",
            "rating",
        ]
    ].sort_values(
        "discount_percentage",
        ascending=False,
    )

    st.subheader("Highest Discounted Products")

    st.dataframe(
        pricing_table.head(20),
        use_container_width=True,
        hide_index=True,
    )


# ==================================================
# 9. SENTIMENT ANALYSIS
# ==================================================

elif page == "Sentiment Analysis":

    st.title("💬 Review Sentiment Analysis")

    if sentiment.empty:
        show_missing_artifact(
            "Sentiment report not found. Run the NLP pipeline first."
        )
    else:
        if not sentiment_distribution.empty:
            col1, col2, col3 = st.columns(3)

            counts = dict(
                zip(
                    sentiment_distribution["sentiment"],
                    sentiment_distribution["record_count"],
                )
            )

            col1.metric(
                "Positive Text Records",
                int(counts.get("Positive", 0)),
            )

            col2.metric(
                "Neutral Text Records",
                int(counts.get("Neutral", 0)),
            )

            col3.metric(
                "Negative Text Records",
                int(counts.get("Negative", 0)),
            )

            fig = px.pie(
                sentiment_distribution,
                names="sentiment",
                values="record_count",
                title="Sentiment Distribution",
                hole=0.4,
            )

            st.plotly_chart(fig, use_container_width=True)

        st.subheader("Product Sentiment Summary")

        st.dataframe(
            sentiment.sort_values(
                "average_compound_score",
                ascending=False,
            ),
            use_container_width=True,
            hide_index=True,
        )

        st.info(
            "Sentiment is estimated using VADER on combined text "
            "records. It is not a verified label for each individual review."
        )


# ==================================================
# 10. MACHINE LEARNING
# ==================================================

elif page == "Machine Learning":

    st.title("🧠 Machine Learning")

    st.subheader("Product Segmentation")

    if "product_segment" in product_data.columns:
        segment_summary = (
            product_data.groupby("product_segment")
            .agg(
                product_count=("product_id", "count"),
                average_price=("discounted_price", "mean"),
                average_rating=("rating", "mean"),
                average_discount=("discount_percentage", "mean"),
            )
            .reset_index()
        )

        st.dataframe(
            segment_summary.round(2),
            use_container_width=True,
            hide_index=True,
        )

        fig = px.scatter(
            product_data,
            x="discounted_price",
            y="rating",
            color=product_data["product_segment"].astype(str),
            hover_name="product_name",
            title="Product Segments",
        )

        st.plotly_chart(fig, use_container_width=True)
    else:
        show_missing_artifact(
            "Product segmentation results are not available."
        )

    st.divider()

    st.subheader("Anomaly Detection")

    if "anomaly_status" in product_data.columns:
        anomaly_counts = (
            product_data["anomaly_status"]
            .value_counts()
            .reset_index()
        )

        anomaly_counts.columns = ["Status", "Products"]

        fig = px.bar(
            anomaly_counts,
            x="Status",
            y="Products",
            color="Status",
            title="Product Anomaly Detection Results",
        )

        st.plotly_chart(fig, use_container_width=True)

        flagged = product_data[
            product_data["anomaly_status"] == "Investigate"
        ]

        st.write("Products flagged for investigation")

        st.dataframe(
            flagged[
                [
                    "product_name",
                    "actual_price",
                    "discounted_price",
                    "rating",
                    "anomaly_score",
                ]
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        show_missing_artifact(
            "Anomaly detection results are not available."
        )

    st.divider()

    st.subheader("Rating Prediction Model")

    if metrics:
        baseline = metrics.get("baseline", {})
        forest = metrics.get("random_forest", {})

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Random Forest MAE",
            safe_metric_value(forest.get("MAE", float("nan"))),
        )

        col2.metric(
            "Random Forest RMSE",
            safe_metric_value(forest.get("RMSE", float("nan"))),
        )

        col3.metric(
            "Random Forest R²",
            safe_metric_value(forest.get("R2", float("nan"))),
        )

        st.write("**Model assessment**")
        st.write(metrics.get("assessment", "No assessment available."))

        comparison = pd.DataFrame({
            "Model": ["Average Rating Baseline", "Random Forest"],
            "MAE": [
                baseline.get("MAE"),
                forest.get("MAE"),
            ],
        })

        fig = px.bar(
            comparison,
            x="Model",
            y="MAE",
            color="Model",
            title="Baseline vs Random Forest",
        )

        st.plotly_chart(fig, use_container_width=True)

        if not rating_predictions.empty:
            st.subheader("Test Set Predictions")

            st.dataframe(
                rating_predictions.head(100),
                use_container_width=True,
                hide_index=True,
            )
    else:
        show_missing_artifact(
            "Rating prediction metrics are not available."
        )


# ==================================================
# 11. AI INSIGHTS
# ==================================================

elif page == "AI Insights":

    st.title("✨ Automated AI Insights")

    if insights_markdown:
        st.markdown(insights_markdown)
    else:
        show_missing_artifact(
            "Automated insights report not found. "
            "Run src/ai/insight_generator.py first."
        )


# ==================================================
# 12. DATA EXPLORER
# ==================================================

elif page == "Data Explorer":

    st.title("🔎 Product Data Explorer")

    st.write(
        "Explore and filter the cleaned product dataset."
    )

    filtered = product_data.copy()

    if "category" in filtered.columns:
        categories = sorted(
            filtered["category"].dropna().astype(str).unique()
        )

        selected_categories = st.multiselect(
            "Select categories",
            categories,
        )

        if selected_categories:
            filtered = filtered[
                filtered["category"].astype(str).isin(
                    selected_categories
                )
            ]

    if "rating" in filtered.columns:
        rating_range = st.slider(
            "Minimum rating",
            min_value=0.0,
            max_value=5.0,
            value=0.0,
            step=0.1,
        )

        filtered = filtered[
            filtered["rating"].isna()
            | (filtered["rating"] >= rating_range)
        ]

    search = st.text_input("Search product name")

    if search:
        filtered = filtered[
            filtered["product_name"]
            .astype(str)
            .str.contains(search, case=False, na=False)
        ]

    st.metric("Matching Products", f"{len(filtered):,}")

    st.dataframe(
        filtered,
        use_container_width=True,
        hide_index=True,
    )

    csv = filtered.to_csv(index=False).encode("utf-8")

    st.download_button(
        "Download Filtered Data as CSV",
        data=csv,
        file_name="insightai_filtered_products.csv",
        mime="text/csv",
    )


# ==================================================
# 13. FOOTER
# ==================================================

st.sidebar.divider()
st.sidebar.caption("InsightAI | Intelligent Analytics Platform")
st.sidebar.caption("Built with Streamlit and Python")
