import pandas as pd


def load_data(path: str) -> pd.DataFrame:
    """Load CSV data."""
    return pd.read_csv(path)


def convert_to_datetime(df: pd.DataFrame, columns: list) -> pd.DataFrame:
    """Convert selected columns to datetime."""
    df = df.copy()
    for col in columns:
        df[col] = pd.to_datetime(df[col])
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Remove duplicate rows."""
    return df.drop_duplicates().copy()


def missing_values_summary(df: pd.DataFrame) -> pd.Series:
    """Return missing value count per column."""
    return df.isnull().sum().sort_values(ascending=False)


def clean_fraud_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean Fraud_Data.csv."""
    df = df.copy()

    df = convert_to_datetime(df, ["signup_time", "purchase_time"])
    df = remove_duplicates(df)

    categorical_cols = ["source", "browser", "sex"]
    for col in categorical_cols:
        df[col] = df[col].astype(str).str.strip()

    return df


def clean_creditcard_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean creditcard.csv."""
    df = df.copy()
    df = remove_duplicates(df)
    return df