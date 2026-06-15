import numpy as np
import pandas as pd


def convert_ip_to_int(ip):
    try:
        return int(float(ip))
    except:
        return np.nan

def prepare_ip_data(ip_df):
    ip_df = ip_df.copy()

    ip_df["lower_bound_ip_address"] = (
        ip_df["lower_bound_ip_address"]
        .astype(np.int64)
    )

    ip_df["upper_bound_ip_address"] = (
        ip_df["upper_bound_ip_address"]
        .astype(np.int64)
    )

    return ip_df.sort_values(
        "lower_bound_ip_address"
    )
def prepare_fraud_ips(fraud_df):
    fraud_df = fraud_df.copy()

    fraud_df["ip_int"] = (
        fraud_df["ip_address"]
        .apply(convert_ip_to_int)
    )

    fraud_df = fraud_df.dropna(subset=["ip_int"])

    fraud_df["ip_int"] = fraud_df["ip_int"].astype("int64")

    return fraud_df.sort_values("ip_int")
def map_ip_to_country(fraud_df, ip_df):
    fraud_df = fraud_df.copy()

    merged = pd.merge_asof(
        fraud_df,
        ip_df,
        left_on="ip_int",
        right_on="lower_bound_ip_address",
        direction="backward"
    )

    merged.loc[
        merged["ip_int"] > merged["upper_bound_ip_address"],
        "country"
    ] = "Unknown"

    merged["country"] = merged["country"].fillna("Unknown")

    return merged