import pandas as pd

# Load the raw orders dataset
df = pd.read_csv("data/raw/orders.csv")

# Columns required for the five-number summary and outlier analysis
columns = [
    "order_value_inr",
    "delivery_distance_km",
    "actual_delivery_min",
    "restaurant_rating"
]

report = []

report.append("# Exploratory Data Analysis – Part A\n")
report.append("Dataset: `data/raw/orders.csv`\n")

# --------------------------------------------------
# 1. Five-number summary
# --------------------------------------------------

report.append("## 1. Five-number Summary\n")

summary = df[columns].describe().loc[
    ["min", "25%", "50%", "75%", "max"]
]

report.append(summary.to_markdown())

# --------------------------------------------------
# 2. Skewness
# --------------------------------------------------

report.append("\n## 2. Skewness Analysis\n")

skewness = df[columns].skew().sort_values(
    key=lambda x: x.abs(),
    ascending=False
)

report.append(skewness.to_frame("Skewness").to_markdown())

most_skewed = skewness.index[0]
skew_value = skewness.iloc[0]

report.append(
    f"\nThe most skewed column is **{most_skewed}**, "
    f"with a skewness value of **{skew_value:.4f}**."
)

if skew_value > 0:
    report.append(
        "Its positive skewness indicates a longer right tail."
    )
else:
    report.append(
        "Its negative skewness indicates a longer left tail."
    )

# --------------------------------------------------
# 3. Outliers using the 1.5 x IQR rule
# --------------------------------------------------

report.append("\n## 3. Outlier Analysis (1.5 × IQR Rule)\n")

outlier_results = []

for col in columns:

    data = df[col].dropna()

    Q1 = data.quantile(0.25)
    Q3 = data.quantile(0.75)

    IQR = Q3 - Q1

    lower_fence = Q1 - 1.5 * IQR
    upper_fence = Q3 + 1.5 * IQR

    outliers = data[
        (data < lower_fence) | (data > upper_fence)
    ]

    outlier_results.append({
        "Column": col,
        "Q1": round(Q1, 2),
        "Q3": round(Q3, 2),
        "IQR": round(IQR, 2),
        "Lower Fence": round(lower_fence, 2),
        "Upper Fence": round(upper_fence, 2),
        "Outlier Count": len(outliers)
    })

outlier_df = pd.DataFrame(outlier_results)

report.append(outlier_df.to_markdown(index=False))

# --------------------------------------------------
# 4. Correlation with refund_requested
# --------------------------------------------------

report.append("\n## 4. Correlation with Refund Requested\n")

numeric_df = df.select_dtypes(include="number")

correlations = (
    numeric_df.corr()["refund_requested"]
    .drop("refund_requested")
)

correlations = correlations.reindex(
    correlations.abs().sort_values(ascending=False).index
)

report.append(
    correlations.to_frame("Correlation").to_markdown()
)

# --------------------------------------------------
# 5. Refund rates by different categories
# --------------------------------------------------

report.append("\n## 5. Refund Rates by Category\n")

group_columns = [
    "city_tier",
    "payment_mode",
    "weather"
]

for col in group_columns:

    refund_rates = (
        df.groupby(col)["refund_requested"]
        .mean()
        .mul(100)
        .round(2)
        .reset_index(name="Refund Rate (%)")
    )

    report.append(f"\n### Refund Rate by {col}\n")
    report.append(refund_rates.to_markdown(index=False))

# --------------------------------------------------
# Save the report
# --------------------------------------------------

with open("docs/eda_findings.md", "w", encoding="utf-8") as file:
    file.write("\n\n".join(report))

print("EDA completed successfully!")
print("Report saved to docs/eda_findings.md")