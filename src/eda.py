import numpy as np
import pandas as pd

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["service_time_raw"] = df["finish_time"] - df["start_time"]
    df["service_time"] = df["service_time_raw"].clip(lower=0)
    df["inter_arrival"] = df["arrival_time"].diff()
    return df

def summary_stats(df: pd.DataFrame) -> dict:
    st_pos = df["service_time"].dropna()
    st_pos = st_pos[st_pos > 0]

    out = {
        "n_rows": int(len(df)),
        "mean_wait": float(df["wait_time"].mean()) if df["wait_time"].notna().any() else float("nan"),
        "p95_wait": float(df["wait_time"].quantile(0.95)) if df["wait_time"].notna().any() else float("nan"),
        "mean_queue_len": float(df["queue_length"].mean()) if df["queue_length"].notna().any() else float("nan"),
        "mean_service_time_pos": float(st_pos.mean()) if len(st_pos) else float("nan"),
        "valid_wait_rows": int(df["wait_time"].notna().sum()),
        "valid_queue_rows": int(df["queue_length"].notna().sum()),
    }
    return out

def propose_service_time(df: pd.DataFrame) -> float:
    st_pos = df["service_time"].dropna()
    st_pos = st_pos[st_pos > 0]
    if len(st_pos) > 0:
        return float(st_pos.mean())

    wt = df["wait_time"].dropna()
    wt = wt[wt > 0]
    if len(wt) > 0:
        return float(np.median(wt))

    return 1.0
