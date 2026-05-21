import streamlit as st
import pandas as pd
import plotly.express as px
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer
from reportlab.lib.styles import getSampleStyleSheet
from io import BytesIO

from prep import load_default_data, preprocess_data
from clustering import run_kmeans
from optimization import run_feature_optimization
from evaluation import evaluate_clusters


def convert_to_excel(df):
    output = BytesIO()

    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Hasil Clustering")

    return output.getvalue()

def create_pdf_report(metrics, summary):
    output = BytesIO()

    doc = SimpleDocTemplate(output)
    styles = getSampleStyleSheet()

    elements = []

    elements.append(
        Paragraph("Laporan Hasil Clustering UMMI", styles["Title"])
    )

    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph(
            f"Silhouette Score: {metrics['Silhouette Score']}",
            styles["Normal"]
        )
    )

    elements.append(
        Paragraph(
            f"Davies-Bouldin Index: {metrics['Davies-Bouldin Index']}",
            styles["Normal"]
        )
    )

    elements.append(Spacer(1, 20))

    for _, row in summary.iterrows():
        elements.append(
            Paragraph(
                f"{row['Kategori']}: {row['Jumlah Santri']} santri",
                styles["Normal"]
            )
        )

    doc.build(elements)

    output.seek(0)

    return output
st.set_page_config(
    page_title="UMMI Clustering Prototype",
    page_icon="📊",
    layout="wide"
)

st.title("📊 Prototype Sistem Pengelompokan Kemampuan Membaca Al-Qur’an")
st.markdown("""
Prototype implementasi algoritma **K-Means Clustering**
dengan optimasi **Particle Swarm Optimization (PSO)**.
""")

# LOAD DATA
uploaded_files = st.sidebar.file_uploader(
    "Upload Dataset Excel",
    type=["xlsx"],
    accept_multiple_files=True,
    key="dataset_upload"
)

if st.sidebar.button("Reset Upload"):
    st.cache_data.clear()
    st.rerun()

if uploaded_files:
    dataframes = []

    for file in uploaded_files:
        df = pd.read_excel(file)
        dataframes.append(df)

    raw_data = pd.concat(dataframes, ignore_index=True)

else:
    raw_data = load_default_data()

if raw_data.empty:
    st.error("Dataset belum tersedia. Upload file Excel atau gunakan dataset default.")
    st.stop()
# SIDEBAR
st.sidebar.header("⚙️ Pengaturan")

num_clusters = st.sidebar.slider(
    "Jumlah Cluster",
    2,
    5,
    3
)

use_optimization = st.sidebar.checkbox(
    "Gunakan Optimasi Fitur (PSO)"
)

# DASHBOARD
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Record Awal", len(raw_data))

with col2:
    st.metric("Jumlah Atribut", len(raw_data.columns))

with col3:
    st.metric("Jumlah Cluster", num_clusters)

# DATASET
st.subheader("1. Dataset Awal")
st.dataframe(raw_data.head(10), use_container_width=True)

# PREPROCESSING
clean_data = preprocess_data(raw_data)

st.subheader("2. Hasil Preprocessing")

col4, col5 = st.columns(2)

with col4:
    st.metric("Record Sebelum", len(raw_data))

with col5:
    st.metric("Santri Setelah Agregasi", len(clean_data))

st.dataframe(clean_data.head(10), use_container_width=True)

# FEATURES
features = [
    "Nilai Koordinator",
    "Nilai Kefasihan",
    "Nilai Kelancaran",
    "Nilai Kecepatan"
]

# PSO
if use_optimization:
    selected_features = run_feature_optimization(clean_data[features])
    st.success(f"Fitur terpilih hasil PSO: {selected_features}")
else:
    selected_features = features

# CLUSTERING
result_data, model = run_kmeans(
    clean_data,
    selected_features,
    num_clusters
)

# EVALUATION
metrics = evaluate_clusters(
    result_data[selected_features],
    result_data["Cluster"]
)

st.subheader("3. Evaluasi Model")

col6, col7 = st.columns(2)

with col6:
    st.metric("Silhouette Score", metrics["Silhouette Score"])

with col7:
    st.metric("Davies-Bouldin Index", metrics["Davies-Bouldin Index"])

# RESULT
st.subheader("4. Hasil Clustering")
st.dataframe(result_data, use_container_width=True)

# SUMMARY
summary = result_data.groupby("Kategori").size().reset_index(name="Jumlah Santri")

st.subheader("5. Ringkasan Cluster")
st.dataframe(summary, use_container_width=True)

# VISUAL
st.subheader("6. Visualisasi Cluster")

fig_bar = px.bar(
    summary,
    x="Kategori",
    y="Jumlah Santri",
    color="Kategori",
    title="Distribusi Jumlah Santri per Cluster"
)

st.plotly_chart(fig_bar, use_container_width=True)

if len(selected_features) >= 2:
    fig_scatter = px.scatter(
        result_data,
        x=selected_features[0],
        y=selected_features[1],
        color="Kategori",
        title="Visualisasi Hasil Clustering"
    )

    st.plotly_chart(fig_scatter, use_container_width=True)

# EXPORT
st.subheader("7. Export Hasil")

excel_data = convert_to_excel(result_data)

st.download_button(
    label="📥 Download Hasil Clustering (Excel)",
    data=excel_data,
    file_name="hasil_clustering_ummi.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
)
pdf_data = create_pdf_report(metrics, summary)

st.download_button(
    label="📄 Download Laporan PDF",
    data=pdf_data,
    file_name="laporan_clustering_ummi.pdf",
    mime="application/pdf"
)

# FOOTER
st.markdown("---")
st.caption(
    "Prototype Penelitian Tesis - Pengelompokan Kemampuan Membaca Al-Qur’an Menggunakan K-Means dan PSO"
)