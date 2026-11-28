# InsightAI – Intelligent Product Analytics Platform

An AI-powered analytics platform that transforms Amazon product data into actionable insights using Exploratory Data Analysis (EDA), Machine Learning, Natural Language Processing (NLP), and interactive visualizations.

**Live Demo:** https://insightai-project.streamlit.app/  
**GitHub Repository:** https://github.com/c-mulge/InsightAI

---

## Overview

InsightAI is an end-to-end product analytics platform designed to analyse product pricing, discounts, ratings, customer reviews, and category-level performance.

The platform combines traditional data analytics with machine learning and NLP techniques to identify product segments, detect pricing anomalies, predict product ratings, analyse review sentiment, and generate automated analytical insights.

It also provides an interactive Streamlit dashboard that allows users to explore the analytical results.

## Key Features

### 1. Exploratory Data Analysis

- Dataset profiling and data quality assessment.
- Product and category-level analysis.
- Product rating distribution.
- Discount and pricing distribution.
- Review analysis and frequently occurring words.
- Interactive Plotly visualizations.

### 2. Pricing Analytics

- Actual price versus discounted price analysis.
- Discount percentage distribution.
- Price and rating relationships.
- Identification of unusual pricing patterns.
- Category-level pricing comparisons.

### 3. Product Segmentation

- K-Means clustering for product segmentation.
- Silhouette score-based cluster selection.
- Product segment profiling.
- Visualization of product clusters.

### 4. Anomaly Detection

- Isolation Forest-based anomaly detection.
- Identification of unusual product pricing and rating patterns.
- Generation of products requiring further investigation.

### 5. Rating Prediction

- Random Forest Regressor for product rating prediction.
- Dummy Regressor as a baseline model.
- Model evaluation using:
  - Mean Absolute Error (MAE)
  - Root Mean Squared Error (RMSE)
  - R² Score
  - Cross-validation
- Feature importance analysis.

### 6. Sentiment Analysis

- NLP-based analysis of product review titles and content.
- Positive, negative, and neutral sentiment classification.
- Product-level sentiment summaries.
- Sentiment distribution visualizations.

### 7. Automated AI Insights

- Automated generation of analytical findings.
- Identification of important patterns and trends.
- Structured insights in JSON and Markdown formats.

### 8. Interactive Dashboard

The Streamlit dashboard provides the following sections:

- Dashboard Overview
- Product Analytics
- Category Analytics
- Pricing Analytics
- Sentiment Analysis
- Machine Learning
- AI Insights
- Data Explorer

## Technology Stack

| Category             | Technologies                |
| -------------------- | --------------------------- |
| Programming Language | Python                      |
| Data Processing      | Pandas, NumPy               |
| Visualization        | Plotly, Matplotlib, Seaborn |
| Machine Learning     | Scikit-learn                |
| NLP                  | VADER Sentiment Analysis    |
| Dashboard            | Streamlit                   |
| Data Storage         | CSV, JSON                   |
| Model Persistence    | Joblib                      |
| Version Control      | Git, GitHub                 |
| Deployment           | Streamlit Community Cloud   |

## Project Architecture

```text
InsightAI/
│
├── app.py
├── requirements.txt
├── .gitignore
│
├── assets/
│   └── charts/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│   ├── product_anomaly_detector.joblib
│   ├── product_segmentation.joblib
│   └── rating_prediction_model.joblib
│
├── reports/
│   ├── ai_insights/
│   ├── analytics/
│   ├── ml/
│   └── nlp/
│
└── src/
    ├── ai/
    ├── analytics/
    ├── ingestion/
    ├── ml/
    └── preprocessing/
```

## Dataset

**Source:** [Amazon Sales Dataset – Kaggle](https://www.kaggle.com/datasets/karkavelrajaj/amazon-sales-dataset)

The dataset contains Amazon product information, pricing details, ratings, and customer review-related fields.

Key analytical attributes include:

- Product name and category
- Actual and discounted prices
- Discount percentage
- Product rating and rating count
- Review titles and review content

The project uses product-level aggregation for relevant analytical and machine learning tasks.

**Important:** This dataset is used for product, pricing, rating, and review analytics. It does not contain verified transaction-level sales data, so the project does not claim to measure actual revenue, sales volume, or purchasing behaviour.

## Installation and Setup

### Prerequisites

- Python 3.13
- Git
- Visual Studio Code (recommended)

### 1. Clone the repository

```bash
git clone https://github.com/c-mulge/InsightAI.git
```

### 2. Navigate to the project directory

```bash
cd InsightAI
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Prepare the dataset

Place the cleaned dataset at:

```text
data/processed/products_cleaned.csv
```

The raw dataset and processed dataset are not included in the repository's public source files.

### 7. Run the dashboard

```bash
streamlit run app.py
```

The application will open in your browser.

## Machine Learning Models

| Task                 | Algorithm               | Purpose                                    |
| -------------------- | ----------------------- | ------------------------------------------ |
| Product Segmentation | K-Means                 | Group similar products                     |
| Anomaly Detection    | Isolation Forest        | Identify unusual product patterns          |
| Rating Prediction    | Random Forest Regressor | Predict product ratings                    |
| Baseline Evaluation  | Dummy Regressor         | Establish a baseline for rating prediction |
| Sentiment Analysis   | VADER                   | Classify review sentiment                  |

## Deployment

InsightAI is deployed using **Streamlit Community Cloud**.

The deployed application provides an interactive interface for exploring product analytics and generated insights.

## Limitations

- Analysis is based on the available dataset and its quality.
- Review text may contain multiple reviews combined within individual records.
- Sentiment classification is dependent on the limitations of the sentiment analysis approach.
- Rating predictions represent model estimates, not guaranteed customer ratings.
- Anomaly detection identifies unusual patterns that require further investigation; it does not establish that a product is fraudulent.
- The dataset does not provide verified transaction-level sales information.

## Future Enhancements

- Integration of additional product datasets.
- Advanced NLP using transformer-based models.
- Improved product recommendation capabilities.
- More sophisticated time-based analysis when suitable historical data becomes available.
- Enhanced automated insight generation.
- Additional model evaluation and explainability techniques.

## Author

**Channveer Mulge**

M.Sc. Data Science Student | Data Analytics | Machine Learning | AI

GitHub: [@c-mulge](https://github.com/c-mulge)

---

_InsightAI – Turning product data into meaningful analytical insights._
