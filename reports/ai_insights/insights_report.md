# InsightAI - Automated Analytics Report

Total insights generated: 12

---

## 1. Overall product rating

**Category:** Product Analytics

The average rating across 1350 products with available ratings is 4.09 out of 5.

**Evidence:**

```json
{
  "average_rating": 4.09,
  "rated_products": 1350
}
```

**Recommended investigation:** Use this as a baseline when comparing product categories.

---

## 2. Highly rated products

**Category:** Product Analytics

5 products meet the criteria of at least 4.5 average rating and 100 ratings. Examples include: Swiffer Instant Electric Water Heater Faucet Tap Home-Kitchen Instantaneous Water Heater Tank less for Tap, LED Electric Head Water Heaters Tail Gallon Comfort(3000W) ((Pack of 1)), Instant Pot Air Fryer, Vortex 2QT, Touch Control Panel, 360° EvenCrisp™ Technology, Uses 95 % less Oil, 4-in-1 Appliance: Air Fry, Roast, Bake, Reheat (Vortex 1.97Litre, Black), Spigen EZ Fit Tempered Glass Screen Protector for iPhone 14 Pro Max - 2 Pack (Sensor Protection).

**Evidence:**

```json
{
  "minimum_rating": 4.5,
  "minimum_rating_count": 100,
  "qualifying_products": 5
}
```

**Recommended investigation:** Investigate the features and customer feedback of these products.

---

## 3. Highest rating count

**Category:** Product Analytics

Amazon Basics High-Speed HDMI Cable, 6 Feet (2-Pack),Black has the highest rating count among the products in the dataset: 426,973.

**Evidence:**

```json
{
  "product_id": "B014I8SX4Y",
  "rating_count": 426973
}
```

**Recommended investigation:** Investigate the customer feedback associated with this product.

---

## 4. Highest-rated category

**Category:** Category Analytics

OfficeProducts has the highest average product rating among categories containing at least five products: 4.31/5.

**Evidence:**

```json
{
  "category": "OfficeProducts",
  "average_rating": 4.31,
  "product_count": 31
}
```

**Recommended investigation:** Investigate this category's products and customer reviews.

---

## 5. Lowest-rated category

**Category:** Category Analytics

Home&Kitchen has the lowest average product rating among categories containing at least five products: 4.04/5.

**Evidence:**

```json
{
  "category": "Home&Kitchen",
  "average_rating": 4.04,
  "product_count": 448
}
```

**Recommended investigation:** Review individual product ratings and customer complaints in this category.

---

## 6. Largest category by product coverage

**Category:** Category Analytics

Electronics contains 490 distinct products in this dataset.

**Evidence:**

```json
{
  "category": "Electronics",
  "product_count": 490
}
```

**Recommended investigation:** Use this category as a starting point for deeper product-level analysis.

---

## 7. Average product discount

**Category:** Pricing Analytics

The average calculated discount across 1351 products is 46.67%.

**Evidence:**

```json
{
  "average_discount": 46.67,
  "average_savings": 2385.78,
  "products_analyzed": 1351
}
```

**Recommended investigation:** Compare discount levels across categories before making pricing decisions.

---

## 8. Discount and rating relationship

**Category:** Pricing Analytics

The Pearson correlation between listed discount percentage and average product rating is -0.162, indicating a weak linear relationship.

**Evidence:**

```json
{
  "correlation": -0.162,
  "sample_size": 1350
}
```

**Recommended investigation:** Investigate this relationship further. Correlation does not establish that discounts cause higher or lower ratings.

---

## 9. Price comparison

**Category:** Pricing Analytics

The median discounted product price is ₹899.00, compared with a median original price of ₹1,790.00.

**Evidence:**

```json
{
  "median_discounted_price": 899.0,
  "median_actual_price": 1790.0
}
```

**Recommended investigation:** Explore pricing distributions by product category.

---

## 10. Unusual product prices

**Category:** Anomaly Detection

209 products fall outside the IQR price boundaries. These are statistical outliers, not necessarily incorrect prices.

**Evidence:**

```json
{
  "outlier_count": 209,
  "lower_boundary": 0.0,
  "upper_boundary": 4911.5,
  "method": "Interquartile Range"
}
```

**Recommended investigation:** Inspect these products individually to distinguish premium products from possible pricing errors.

---

## 11. Missing information

**Category:** Data Quality

The cleaned dataset contains 11 missing field values across 1465 records and 23 columns.

**Evidence:**

```json
{
  "missing_cells": 11,
  "records": 1465,
  "columns": 23
}
```

**Recommended investigation:** Review missing values in important analytical fields before using the data for modelling.

---

## 12. Repeated product records

**Category:** Data Quality

114 records share product IDs with earlier records. These are retained because repeated IDs do not automatically mean duplicate observations.

**Evidence:**

```json
{
  "records": 1465,
  "repeated_product_id_records": 114,
  "unique_products": 1351
}
```

**Recommended investigation:** Use product-level aggregation for product comparisons and preserve row-level records for review analysis.

---
