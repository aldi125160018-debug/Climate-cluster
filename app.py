import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

st.set_page_config(
    page_title="Climate Cluster",
    page_icon="🌦️",
    layout="wide"
)

st.title("🌦️ CLIMATE CLUSTER")
st.subheader("Local Weather & Climate Analyzer")
st.write("Analisis cuaca lokal Provinsi Lampung")

k = st.sidebar.slider("Jumlah Cluster", 2, 5, 3)

file = st.file_uploader("Upload Data Cuaca CSV", type="csv")

if file:
    df = pd.read_csv(file)

    if "Suhu" in df.columns and "Curah_Hujan" in df.columns:
        data = df[["Suhu", "Curah_Hujan"]].copy()

        data["Suhu"] = pd.to_numeric(data["Suhu"], errors="coerce")
        data["Curah_Hujan"] = pd.to_numeric(data["Curah_Hujan"], errors="coerce")
        data = data.dropna()

        if len(data) <= k:
            st.error("Jumlah data harus lebih banyak dari jumlah cluster.")
        else:
            scaler = StandardScaler()
            scaled = scaler.fit_transform(data)

            model = KMeans(
                n_clusters=k,
                random_state=42,
                n_init=10
            )

            data["Cluster"] = model.fit_predict(scaled)

            st.subheader("Hasil Analisis")
            st.metric("Jumlah Data", len(data))
            st.metric("Jumlah Cluster", k)

            score = silhouette_score(scaled, data["Cluster"])
            st.metric("Silhouette Score", round(score, 3))

            fig = px.scatter(
                data,
                x="Suhu",
                y="Curah_Hujan",
                color="Cluster",
                title="Hasil K-Means Clustering"
            )

            st.plotly_chart(fig, use_container_width=True)

            st.subheader("Karakteristik Cluster")
            st.dataframe(
                data.groupby("Cluster")[["Suhu", "Curah_Hujan"]].mean()
            )

            st.download_button(
                "Download Hasil CSV",
                data.to_csv(index=False).encode("utf-8"),
                "hasil_clustering.csv",
                "text/csv"
            )
    else:
        st.error("Kolom wajib: Suhu dan Curah_Hujan")
else:
    st.info("Silakan upload dataset cuaca dalam format CSV.")

st.caption("Climate Cluster | PKM-KC | Versi 1.0")
