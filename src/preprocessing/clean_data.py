
import pandas as pd
import json

from pathlib import Path


# Project directories
ROOT = Path(__file__).resolve().parents[2]

RAW_PATH = ROOT / "data" / "raw" / "dataset.csv"

PROCESSED_DIR = ROOT / "data" / "processed"

OUTPUT_PATH = PROCESSED_DIR / "products_cleaned.csv"

REPORT_PATH = ROOT / "reports" / "data_quality_report.json"


def load_data():

    print("\nLoading original dataset...")

    if not RAW_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_PATH}"
        )

    df = pd.read_csv(
        RAW_PATH,
        encoding="utf-8-sig"
    )

    print("Original shape:", df.shape)

    return df


def clean_text_columns(df):

    print("\nCleaning text columns...")

    text_columns = df.select_dtypes(
        include=["object"]
    ).columns

    for col in text_columns:

        df[col] = df[col].apply(
            lambda x: x.strip() if isinstance(x, str) else x
        )

    return df


def convert_numeric_columns(df):

    print("\nConverting numeric columns...")

    # Convert currency columns
    currency_columns = [
        "discounted_price",
        "actual_price"
    ]

    for col in currency_columns:

        df[col] = pd.to_numeric(
            df[col]
            .astype("string")
            .str.replace("₹", "", regex=False)
            .str.replace(",", "", regex=False)
            .str.strip(),
            errors="coerce"
        )

    # Convert discount percentage
    df["discount_percentage"] = pd.to_numeric(
        df["discount_percentage"]
        .astype("string")
        .str.replace("%", "", regex=False)
        .str.strip(),
        errors="coerce"
    )

    # Convert rating
    df["rating"] = pd.to_numeric(
        df["rating"],
        errors="coerce"
    )

    # Convert rating count
    df["rating_count"] = pd.to_numeric(
        df["rating_count"]
        .astype("string")
        .str.replace(",", "", regex=False)
        .str.strip(),
        errors="coerce"
    )

    return df


def validate_data(df):

    print("\nValidating data...")

    # Invalid rating values
    invalid_ratings = (
        df["rating"].notna()
        & ~df["rating"].between(0, 5)
    )

    # Invalid prices
    invalid_prices = (
        (df["actual_price"] < 0)
        | (df["discounted_price"] < 0)
    )

    # Invalid discount percentage
    invalid_discounts = (
        df["discount_percentage"].notna()
        & ~df["discount_percentage"].between(0, 100)
    )

    # Negative rating counts
    invalid_rating_counts = df["rating_count"] < 0

    # Set invalid values to missing
    df.loc[invalid_ratings, "rating"] = pd.NA

    df.loc[invalid_prices, [
        "actual_price",
        "discounted_price"
    ]] = pd.NA

    df.loc[invalid_discounts, "discount_percentage"] = pd.NA

    df.loc[invalid_rating_counts, "rating_count"] = pd.NA

    return df


def create_features(df):

    print("\nCreating analytical features...")

    # Price difference
    df["price_difference"] = (
        df["actual_price"] - df["discounted_price"]
    )

    # Recalculate discount percentage
    df["calculated_discount_percentage"] = (
        df["price_difference"]
        / df["actual_price"].where(df["actual_price"] > 0)
    ) * 100

    # Category hierarchy
    category_parts = (
        df["category"]
        .fillna("")
        .str.split("|")
    )

    for level in range(3):

        df[f"category_level_{level + 1}"] = (
            category_parts
            .apply(
                lambda parts: (
                    parts[level].strip()
                    if len(parts) > level and parts[level].strip()
                    else pd.NA
                )
            )
        )

    # Product name length
    df["product_name_length"] = (
        df["product_name"].fillna("").str.len()
    )

    # Review text length
    df["review_content_length"] = (
        df["review_content"].fillna("").str.len()
    )

    return df


def generate_quality_report(original, cleaned):

    report = {

        "original_rows": int(len(original)),

        "cleaned_rows": int(len(cleaned)),

        "original_columns": int(original.shape[1]),

        "cleaned_columns": int(cleaned.shape[1]),

        "exact_duplicate_rows": int(
            original.duplicated().sum()
        ),

        "repeated_product_id_rows": int(
            original["product_id"].duplicated().sum()
        ),

        "unique_products": int(
            cleaned["product_id"].nunique()
        ),

        "missing_values": {
            col: int(count)
            for col, count in cleaned.isna().sum().items()
        },

        "numeric_summary": json.loads(
            cleaned[
                [
                    "actual_price",
                    "discounted_price",
                    "discount_percentage",
                    "rating",
                    "rating_count"
                ]
            ].describe().to_json()
        )
    }

    return report


def main():

    print("=" * 55)
    print("INSIGHTAI - DATA CLEANING PIPELINE")
    print("=" * 55)

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    original = load_data()

    df = original.copy()

    df = clean_text_columns(df)

    df = convert_numeric_columns(df)

    df = validate_data(df)

    df = create_features(df)

    # Save cleaned dataset
    df.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    # Generate quality report
    report = generate_quality_report(
        original,
        df
    )

    with open(
        REPORT_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\n" + "=" * 55)
    print("DATA CLEANING COMPLETED")
    print("=" * 55)

    print("Original records:", len(original))

    print("Cleaned records:", len(df))

    print("Unique products:", df["product_id"].nunique())

    print("New columns:", len(df.columns) - len(original.columns))

    print("\nMissing values after cleaning:")

    print(df.isna().sum())

    print("\nGenerated files:")

    print(OUTPUT_PATH)

    print(REPORT_PATH)


if __name__ == "__main__":
    main()
