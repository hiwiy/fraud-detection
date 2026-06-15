import pandas as pd


def add_time_since_signup(df):
    df = df.copy()

    df["time_since_signup"] = (
        df["purchase_time"] -
        df["signup_time"]
    ).dt.total_seconds()

    return df

def add_hour_of_day(df):
    df = df.copy()

    df["hour_of_day"] = (
        df["purchase_time"]
        .dt.hour
    )

    return df

def add_day_of_week(df):
    df = df.copy()

    df["day_of_week"] = (
        df["purchase_time"]
        .dt.dayofweek
    )

    return df

def add_user_transaction_count(df):
    df = df.copy()

    transaction_count = (
        df.groupby("user_id")
        .size()
        .rename("user_transaction_count")
    )

    df = df.merge(
        transaction_count,
        on="user_id",
        how="left"
    )

    return df

def add_device_transaction_count(df):
    df = df.copy()

    device_count = (
        df.groupby("device_id")
        .size()
        .rename("device_transaction_count")
    )

    df = df.merge(
        device_count,
        on="device_id",
        how="left"
    )

    return df

def engineer_fraud_features(df):

    df = add_time_since_signup(df)

    df = add_hour_of_day(df)

    df = add_day_of_week(df)

    df = add_user_transaction_count(df)

    df = add_device_transaction_count(df)

    return df

def create_transaction_count_features(df):
    df = df.copy()

    df["user_transaction_count"] = (
        df.groupby("user_id")["user_id"]
        .transform("count")
    )

    df["device_transaction_count"] = (
        df.groupby("device_id")["device_id"]
        .transform("count")
    )

    return df


