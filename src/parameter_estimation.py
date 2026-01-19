import pandas as pd
import numpy as np

def estimate_lambda(df: pd.DataFrame) -> float:
    # Cara 1: dari inter_arrival > 0
    if "inter_arrival" in df.columns:
        inter = df["inter_arrival"].dropna()
        inter = inter[inter > 0]
        if len(inter) > 0:
            return 1.0 / float(inter.mean())

    # Cara 2 (fallback): dari rentang arrival_time
    tmin = float(df["arrival_time"].min())
    tmax = float(df["arrival_time"].max())
    dur = tmax - tmin
    if dur > 0:
        return float(len(df) / dur)

    # Kalau benar-benar jelek
    raise ValueError("Tidak bisa estimasi lambda dari data (arrival_time tidak valid).")

def estimate_service_time(df: pd.DataFrame) -> float:
    # Cara 1: service_time positif dari finish-start
    if "service_time" in df.columns:
        s = df["service_time"].dropna()
        s = s[s > 0]
        if len(s) > 0:
            return float(s.mean())

    # Cara 2 (fallback): pakai median wait_time sebagai pendekatan kasar
    # (dipakai hanya agar simulasi tetap jalan)
    if "wait_time" in df.columns:
        w = df["wait_time"].dropna()
        w = w[w > 0]
        if len(w) > 0:
            return float(np.median(w))

    raise ValueError("Tidak bisa estimasi service time dari data (service_time & wait_time tidak valid).")
