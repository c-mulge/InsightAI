
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "data" / "processed" / "products_cleaned.csv"

REPORT_DIR = ROOT / "reports" / "analytics"

CHART_DIR = ROOT / "assets" / "charts"


def load_data():

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "Cleaned dataset not found. Run clean_data.py first."
        )

    df = pd.read_csv(DATA_PATH)

    for col in [
        "actual_price",
        "discounted_price",
        "discount_percentage",
        "rating",
        "rating_count"
    ]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def prepare_directories():

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    CHART_DIR.mkdir(parents=True, exist_ok=True)


def save_chart(fig, filename):

    fig.write_html(
        str(CHART_DIR / filename),
        include_plotlyjs="cdn"
    )

    print(f"Chart saved: {filename}")


def save_table(df, filename):

    df.to_csv(
        REPORT_DIR / filename,
        index=False,
        encoding="utf-8-sig"
    )

    print(f"Report saved: {filename}")
