import pandas as pd
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
DATA_PATH=ROOT / "data" / "raw" / "dataset.csv"
REPORT_PATH=ROOT / "reports" / "dataset_profile.json"

def load_dataset(path):
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    return pd.read_csv(path, encoding="utf-8-sig")

def clean_numeric_columns(df):
    df=df.copy()
    for col in ["discounted_price","actual_price"]:
        df[col]=pd.to_numeric(
            df[col].astype(str)
            .str.replace("₹", "", regex=False)
            .str.replace(",", "", regex=False)
            .str.strip(),
            errors="coerce"
        )

    df["discount_percentage"]=pd.to_numeric(
        df["discount_percentage"].astype(str)
        .str.replace("%","",regex=False)
        .str.strip(),
        errors="coerce"
    )

    df["rating"]=pd.to_numeric(
        df["rating"].astype(str).str.strip(),
        errors="coerce"
    )

    df["rating_count"]=pd.to_numeric(
        df["rating_count"].astype(str)
        .str.replace(",","",regex=False)
        .str.strip(),
        errors="coerce"
    )

    return df


def generate_profile(df):
    numeric_cols=df.select_dtypes(include="number")
    categorical_cols=df.select_dtypes(exclude="number")

    profile={
        "dataset_name":DATA_PATH.name,
        "rows":int(df.shape[0]),
        "columns":int(df.shape[1]),
        "column_names":df.columns.tolist(),
        "missing_values":{
            k:int(v)
            for k,v in df.isna().sum().items()
        },
        "duplicate_rows":int(df.duplicated().sum()),
        "unique_products":int(df["product_id"].nunique()),
        "unique_categories":int(df["category"].nunique()),
        "repeated_product_ids":int(
            df['product_id'].duplicated().sum()
        ),
        "numeric_summary":json.loads(
            numeric_cols.describe().to_json()
        ),
        "categorical_summary": {
            col: int(categorical_cols[col].nunique())
            for col in categorical_cols.columns
        },

        "rating_range_issues": int(
            ((df["rating"] < 0) | (df["rating"] > 5)).sum()
        ),

        "negative_price_values": int(
            ((df["actual_price"] < 0) |
             (df["discounted_price"] < 0)).sum()
        )
    }

    return profile

def main():
    print("\nINSIGHTAI - DATASET PROFILING")
    print("=" * 45)

    df = load_dataset(DATA_PATH)

    print("Original dataset loaded:", df.shape)

    df = clean_numeric_columns(df)

    profile = generate_profile(df)

    REPORT_PATH.parent.mkdir(
        parents=True, exist_ok=True
    )

    with open(REPORT_PATH, "w", encoding="utf-8") as file:
        json.dump(profile, file, indent=4, ensure_ascii=False)

    print("\nDATASET PROFILE")
    print("=" * 45)

    print("Rows:", profile["rows"])
    print("Columns:", profile["columns"])
    print("Unique products:", profile["unique_products"])
    print("Unique categories:", profile["unique_categories"])
    print("Duplicate rows:", profile["duplicate_rows"])

    print("\nMISSING VALUES")

    for col, count in profile["missing_values"].items():
        if count > 0:
            print(f"{col}: {count}")

    print("\nNUMERIC COLUMN TYPES")

    print(df.select_dtypes(include="number").dtypes)

    print("\nNUMERIC SUMMARY")

    print(df.select_dtypes(include="number").describe())

    print("\nProfile saved to:", REPORT_PATH)


if __name__=='__main__':
    main()

