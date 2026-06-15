import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def plot_class_distribution(df, target_col):
    plt.figure(figsize=(6, 4))
    sns.countplot(data=df, x=target_col)
    plt.title(f"Class Distribution: {target_col}")
    plt.show()


def class_percentage(df, target_col):
    return (
        df[target_col]
        .value_counts(normalize=True)
        .mul(100)
        .round(2)
    )


def plot_numeric_distribution(df, column):
    plt.figure(figsize=(8, 4))
    sns.histplot(df[column], kde=True)
    plt.title(column)
    plt.show()


def plot_box_by_target(df, feature, target):
    plt.figure(figsize=(8, 4))
    sns.boxplot(data=df, x=target, y=feature)
    plt.title(f"{feature} vs {target}")
    plt.show()


def correlation_heatmap(df):
    plt.figure(figsize=(12, 8))
    sns.heatmap(
        df.corr(numeric_only=True),
        cmap="coolwarm",
        center=0
    )
    plt.title("Correlation Heatmap")
    plt.show()

def fraud_rate_by_country(df, min_transactions=10):
    country_stats = (
        df.groupby("country")
        .agg(
            total_transactions=("class", "count"),
            fraud_cases=("class", "sum"),
            fraud_rate=("class", "mean")
        )
        .reset_index()
    )

    country_stats["fraud_rate"] = country_stats["fraud_rate"] * 100

    return (
        country_stats[country_stats["total_transactions"] >= min_transactions]
        .sort_values("fraud_rate", ascending=False)
    )