import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

st.set_page_config(page_title="Dashboard Prediksi Harga", layout="wide")
st.title("📊 Dashboard Prediksi Harga Bawang")

# ================= LOAD DATA =================
@st.cache_data
def load_data():
    df = pd.read_csv("alw9.csv", sep=";", encoding="latin1")

    df.columns = df.columns.str.strip()

    df["value"] = (
        df["value"].astype(str)
        .str.replace(".", "", regex=False)
    )

    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df["date"] = pd.to_datetime(df["date"], dayfirst=True)

    df = df.dropna().sort_values("date")
    return df

df = load_data()

# ================= FEATURE =================
def create_features(df):
    df = df.copy()

    df["bulan"] = df["date"].dt.month
    df["hari"] = df["date"].dt.day

    for i in range(1, 8):
        df[f"lag_{i}"] = df["value"].shift(i)

    df["ma7"] = df["value"].rolling(7).mean()

    return df.dropna()

df_feat = create_features(df)

# ================= MODEL =================
X = df_feat.drop(columns=["date", "value"])
y = df_feat["value"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

model = XGBRegressor()
model.fit(X_scaled, y)

# ================= FILTER TANGGAL =================
st.sidebar.header("⚙️ Filter")

selected_date = st.sidebar.date_input(
    "📅 Pilih tanggal",
    value=df["date"].max().date(),
    min_value=df["date"].min().date(),
    max_value=df["date"].max().date()
)

filtered = df[df["date"].dt.date == selected_date]

# ================= METRIC =================
st.subheader("📌 Informasi Harga")

if not filtered.empty:
    current = filtered.iloc[0]

    prev = df[df["date"] < current["date"]].iloc[-1]
    delta = current["value"] - prev["value"]

    col1, col2 = st.columns(2)

    col1.metric("📅 Tanggal", str(current["date"].date()))
    col2.metric(
        "💰 Harga",
        f"{current['value']:,.0f}",
        f"{delta:,.0f}"
    )
else:
    st.warning("Data tidak tersedia pada tanggal ini")

# ================= GRAFIK =================
st.subheader("📈 Grafik Harga")

fig = px.line(df, x="date", y="value", title="Trend Harga Bawang")
fig.add_vline(x=selected_date, line_dash="dash", line_color="red")

st.plotly_chart(fig, use_container_width=True)

# ================= PREDIKSI =================
st.subheader("🔮 Prediksi Harga")

pred_date = st.date_input(
    "📅 Pilih tanggal prediksi",
    value=df["date"].max().date()
)

if st.button("🚀 Jalankan Prediksi"):

    last = df_feat.iloc[-1:].copy()

    last["bulan"] = pred_date.month
    last["hari"] = pred_date.day

    last = last.drop(columns=["date", "value"])

    last_scaled = scaler.transform(last)

    pred = model.predict(last_scaled)[0]

    st.success(f"💰 Prediksi harga: {pred:,.0f}")

# ================= DATA TABLE =================
with st.expander("📄 Lihat Data Lengkap"):
    st.dataframe(df.tail(50))