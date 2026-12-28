import numpy as np
import pandas as pd
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns

df_raw = pd.read_csv("task3_ecommerce_sales_raw-v2.csv")
df = df_raw.drop_duplicates().copy()
df["City"] = df["City"].str.strip().str.title()
df["Order_Date"] = pd.to_datetime(df["Order_Date"])

df["Units"] = df.groupby("Category")["Units"].transform(lambda s: s.fillna(s.median()))
df["Discount"] = df["Discount"].fillna(df["Discount"].median())
df["Customer_Rating"] = df["Customer_Rating"].fillna(df["Customer_Rating"].median())

df["Gross_Sales"] = df["Units"] * df["Unit_Price"]
df["Discount_Amount"] = df["Gross_Sales"] * df["Discount"]
df["Net_Sales"] = df["Gross_Sales"] - df["Discount_Amount"]
df["Total_Cost"] = df["Units"] * df["Unit_Cost"]
df["Profit"] = df["Net_Sales"] - df["Total_Cost"]
df["Profit_Margin_Pct"] = np.where(df["Net_Sales"] > 0, (df["Profit"] / df["Net_Sales"]) * 100, 0)

# Outlier comparison: IQR vs Z-score
q1, q3 = df["Net_Sales"].quantile([0.25, 0.75])
upper_fence = q3 + 1.5 * (q3 - q1)
df["Outlier_IQR"] = df["Net_Sales"] > upper_fence
df["Outlier_Z"] = np.abs(stats.zscore(df["Net_Sales"])) > 3.0
print(f"IQR Outliers: {df['Outlier_IQR'].sum()} | Z-Score (>3) Outliers: {df['Outlier_Z'].sum()}")

# Welch's T-Test: Low Discount (<=10%) vs High Discount (>=15%)
low_m = df.loc[df["Discount"] <= 0.10, "Profit_Margin_Pct"]
high_m = df.loc[df["Discount"] >= 0.15, "Profit_Margin_Pct"]
t_stat, p_val = stats.ttest_ind(low_m, high_m, equal_var=False)
print(f"Welch T-Test -> t = {t_stat:.3f}, p = {p_val:.4e}")

# One-Way ANOVA across Categories
groups = [g["Profit"].values for _, g in df.groupby("Category")]
f_stat, p_anova = stats.f_oneway(*groups)
print(f"One-Way ANOVA -> F = {f_stat:.3f}, p = {p_anova:.4e}")

# OLS Linear Regression (Discount % -> Profit Margin %)
slope, intercept, r_val, p_reg, _ = stats.linregress(df["Discount"]*100, df["Profit_Margin_Pct"])
print(f"OLS Margin = {intercept:.2f} + ({slope:.2f} * Discount%), R^2 = {r_val**2:.3f}")
