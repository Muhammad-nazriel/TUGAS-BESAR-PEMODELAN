import re
import pandas as pd
import numpy as np

REQUIRED_COLUMNS = ["arrival_time", "start_time", "finish_time", "wait_time", "queue_length"]

def _parse_time_to_seconds(x):
    """
    Terima input:
    - angka: 12.5 -> 12.5
    - "00:05:12" -> 312 detik
    - "5 menit" / "5 min" -> 300 detik
    - "120 detik" / "120 s" -> 120 detik
    - "2 jam" -> 7200 detik
    Jika tidak bisa parse -> NaN
    """
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan

    # kalau sudah numerik
    if isinstance(x, (int, float, np.integer, np.floating)):
        return float(x)

    s = str(x).strip().lower()
    if s in ["", "nan", "none", "-", "null"]:
        return np.nan

    # format HH:MM:SS atau MM:SS
    if ":" in s:
        parts = s.split(":")
        try:
            parts = [float(p) for p in parts]
            if len(parts) == 3:
                h, m, sec = parts
                return h * 3600 + m * 60 + sec
            if len(parts) == 2:
                m, sec = parts
                return m * 60 + sec
        except Exception:
            pass

    # ambil angka pertama (boleh desimal)
    m = re.search(r"[-+]?\d*\.?\d+", s)
    if not m:
        return np.nan
    val = float(m.group())

    # unit
    if "jam" in s or "hour" in s or "hr" in s:
        return val * 3600
    if "menit" in s or "minute" in s or "min" in s:
        return val * 60
    if "detik" in s or "second" in s or "sec" in s or "s" == s.strip():
        return val

    # jika tidak ada unit, anggap sudah "detik" (atau unit waktu konsisten di dataset)
    return val


def _parse_int_like(x):
    """
    Untuk queue_length:
    - 3 -> 3
    - "3 orang" -> 3
    - "4 customers" -> 4
    """
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan
    if isinstance(x, (int, np.integer)):
        return int(x)

    s = str(x).strip().lower()
    if s in ["", "nan", "none", "-", "null"]:
        return np.nan

    m = re.search(r"[-+]?\d+", s)
    if not m:
        return np.nan
    return float(m.group())


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)

    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Kolom wajib tidak ditemukan: {missing}. Kolom tersedia: {list(df.columns)}")

    # Parse wait_time & queue_length robust
    df["wait_time"] = df["wait_time"].apply(_parse_time_to_seconds)
    df["queue_length"] = df["queue_length"].apply(_parse_int_like)

    # Parse waktu lain jadi numerik sederhana (kalau memang angka)
    for c in ["arrival_time", "start_time", "finish_time"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    return df
