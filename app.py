import os, sys
sys.path.append(os.path.join(os.path.dirname(__file__), "src"))

import streamlit as st
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_loader import load_data
from eda import add_features, summary_stats, propose_service_time
from simulation import simulate_mm_c


# =========================
# Helper format angka (AMAN)
# =========================
def fmt(x, nd=3):
    try:
        x = float(x)
        if np.isnan(x):
            return "-"
        return f"{x:.{nd}f}"
    except Exception:
        return "-"


# =========================
# PAGE CONFIG + THEME
# =========================
st.set_page_config(page_title="Customer Queue Simulation (SimPy)", layout="wide")

st.markdown("""
<style>
.stApp { background: #F7FAFC; }
.hero {
  background: linear-gradient(90deg, #16A34A 0%, #FACC15 45%, #EF4444 100%);
  border-radius: 18px;
  padding: 16px 18px;
  box-shadow: 0 10px 25px rgba(15, 23, 42, 0.08);
  margin-bottom: 12px;
}
.hero h2 { color: white !important; margin: 0; font-weight: 850; }
.hero p { color: rgba(255,255,255,0.92); margin: 6px 0 0 0; }

.card {
  background: white;
  border: 1px solid rgba(15, 23, 42, 0.10);
  border-radius: 16px;
  padding: 14px 16px;
  box-shadow: 0 8px 18px rgba(15, 23, 42, 0.05);
}
.small { color: rgba(15,23,42,0.65); font-size: 0.92rem; }

section[data-testid="stSidebar"]{
  background: linear-gradient(180deg, rgba(22,163,74,0.06), rgba(250,204,21,0.06), rgba(239,68,68,0.05));
  border-right: 1px solid rgba(15, 23, 42, 0.08);
}
.stButton>button { border-radius: 12px; font-weight: 700; }
</style>
""", unsafe_allow_html=True)


# =========================
# HEADER
# =========================
st.markdown("""
<div class="hero">
  <h2> Simulasi Antrean Layanan Pelanggan</h2>
  <p>Analisis dataset antrean (wait_time & queue_length) dan simulasi M/M/c menggunakan SimPy</p>
</div>
""", unsafe_allow_html=True)


# =========================
# LOAD DATA
# =========================
DATA_PATH = "data/queue_data.csv"
df_raw = load_data(DATA_PATH)
df = add_features(df_raw)

# baris valid untuk observed
df_valid = df.dropna(subset=["wait_time", "queue_length"]).copy()

stats = summary_stats(df_valid)
service_default = propose_service_time(df_valid)


# =========================
# SIDEBAR (WHAT-IF)
# =========================
st.sidebar.header(" Parameter Simulasi (What-if)")

lambda_use = st.sidebar.slider("Laju kedatangan pelanggan (λ)", 0.001, 10.0, 0.5, step=0.001)
service_use = st.sidebar.slider("Rata-rata waktu layanan", 0.001, 50.0, float(service_default), step=0.001)
servers = st.sidebar.slider("Jumlah server (c)", 1, 10, 2)
sim_time = st.sidebar.slider("Durasi simulasi", 200, 20000, 2000, step=100)
seed = st.sidebar.number_input("Seed", 0, 9999999, 42)

run = st.sidebar.button("🚀 Jalankan Simulasi")


# =========================
# INFO CARDS
# =========================
c1, c2, c3 = st.columns(3)

with c1:
    st.markdown(f"""
    <div class="card">
      <b>📦 Dataset</b><br>
      <span class="small">File:</span> <code>{DATA_PATH}</code><br>
      <span class="small">Total baris:</span> {len(df_raw)}<br>
      <span class="small">Baris valid (observed):</span> {len(df_valid)}
    </div>
    """, unsafe_allow_html=True)

with c2:
    st.markdown(f"""
    <div class="card">
      <b>📊 Statistik Observed</b><br>
      <span class="small">Mean wait_time:</span> {fmt(stats.get("mean_wait"))}<br>
      <span class="small">P95 wait_time:</span> {fmt(stats.get("p95_wait"))}<br>
      <span class="small">Mean queue_length:</span> {fmt(stats.get("mean_queue_len"))}<br>
      <span class="small">Valid wait rows:</span> {stats.get("valid_wait_rows", 0)}<br>
      <span class="small">Valid queue rows:</span> {stats.get("valid_queue_rows", 0)}
    </div>
    """, unsafe_allow_html=True)

with c3:
    st.markdown(f"""
    <div class="card">
      <b>🧪 Skenario Simulasi</b><br>
      <span class="small">λ:</span> {lambda_use:.3f}<br>
      <span class="small">Mean service:</span> {service_use:.3f}<br>
      <span class="small">Servers:</span> {servers}<br>
      <span class="small">Sim time:</span> {sim_time}
    </div>
    """, unsafe_allow_html=True)

st.divider()


# =========================
# PREVIEW DATA
# =========================
with st.expander("🔎 Preview data (10 baris)", expanded=False):
    st.dataframe(df_raw.head(10))

st.divider()


# =========================
# EDA OBSERVED
# =========================
colA, colB = st.columns(2)

with colA:
    st.subheader("Distribusi Wait Time (Observed)")
    fig = plt.figure()
    wt = df_valid["wait_time"].dropna().to_numpy()
    if len(wt) == 0:
        plt.text(0.05, 0.55, "Tidak ada data observed valid.\nGunakan hasil simulasi.", fontsize=12)
        plt.axis("off")
    else:
        plt.hist(wt, bins=30)
        plt.xlabel("wait_time")
        plt.ylabel("count")
    st.pyplot(fig)

with colB:
    st.subheader("Distribusi Queue Length (Observed)")
    fig = plt.figure()
    ql = df_valid["queue_length"].dropna().to_numpy()
    if len(ql) == 0:
        plt.text(0.05, 0.55, "Tidak ada data observed valid.\nGunakan hasil simulasi.", fontsize=12)
        plt.axis("off")
    else:
        plt.hist(ql, bins=30)
        plt.xlabel("queue_length")
        plt.ylabel("count")
    st.pyplot(fig)

st.divider()


# =========================
# SIMULATION
# =========================
st.subheader("🚀 Hasil Simulasi M/M/c")

if run:
    result = simulate_mm_c(lambda_use, service_use, servers, sim_time, seed)

    left, right = st.columns(2)

    with left:
        st.markdown("<div class='card'><b>Ringkasan Simulasi</b></div>", unsafe_allow_html=True)
        st.json({
            "served_customers": result["served_customers"],
            "mean_wait (sim)": result["mean_wait"],
            "p95_wait (sim)": result["p95_wait"],
            "mean_queue_length (sim)": result["mean_queue_length"],
        })

    with right:
        st.markdown("<div class='card'><b>Perbandingan Observed vs Simulated</b></div>", unsafe_allow_html=True)
        comp = pd.DataFrame([
            {"metric": "mean_wait", "observed": stats.get("mean_wait"), "simulated": result["mean_wait"]},
            {"metric": "p95_wait", "observed": stats.get("p95_wait"), "simulated": result["p95_wait"]},
            {"metric": "mean_queue_length", "observed": stats.get("mean_queue_len"), "simulated": result["mean_queue_length"]},
        ])
        st.dataframe(comp)

    st.subheader("Distribusi Wait Time (Simulated)")
    fig = plt.figure()
    wsim = np.array(result.get("waiting_times_sample", []), dtype=float)
    if len(wsim) == 0:
        plt.text(0.05, 0.55, "Tidak ada sampel simulasi.\nCoba naikkan sim_time atau turunkan λ.", fontsize=12)
        plt.axis("off")
    else:
        plt.hist(wsim, bins=30)
        plt.xlabel("wait_time (simulated)")
        plt.ylabel("count")
    st.pyplot(fig)

else:
    st.info("Atur parameter di sidebar lalu klik **🚀 Jalankan Simulasi**.")
