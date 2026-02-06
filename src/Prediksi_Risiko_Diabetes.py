from io import BytesIO
import streamlit as st
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
import base64

# Konfigurasi halaman
st.set_page_config(page_title="Prediksi Risiko Diabetes Berdasarkan Gaya Hidup", layout="wide")

# Tabs utama
tabs = st.tabs(["Beranda", "Analisis Data", "Edukasi Diabetes"])

# =================== TAB 1: BERANDA ===================
with tabs[0]:
    st.markdown("""
    <style>
        .main-title {
            font-size: 36px;
            font-weight: 700;
            color: #ffffff;
        }
        .subtitle {
            font-size: 20px;
            color: #7f8c8d;
        }
        .section-title {
            font-size: 26px;
            color: #fff;
            margin-top: 30px;
            margin-bottom: 30px;
            text-align: center;
        }
        .footer {
            font-size: 12px;
            color: #bdc3c7;
            text-align: center;
            margin-top: 50px;
        }
        .feature-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 1rem;
        }
        .feature-box {
            background-color: #f0f2f6;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 2px 5px rgba(0,0,0,0.05);
        }
        .feature-box h4 {
            margin: 0 0 10px 0;
            color: #2c3e50;
        }
        .feature-box p {
            margin: 0;
            color: #7f8c8d;
            font-size: 15px;
        }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="main-title">🩺 Prediksi Risiko Diabetes Berdasarkan Gaya Hidup</div>
    <div class="subtitle">Dengan menggunakan algoritma clustering untuk mengelompokkan pola gaya hidup berisiko</div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="section-title">Tentang Aplikasi</div>
    <p>Aplikasi ini dirancang untuk memvisualisasikan dan menganalisis potensi risiko diabetes berdasarkan pola hidup seperti aktivitas fisik, konsumsi makanan, dan kebiasaan lainnya. Dengan teknik KMeans Clustering dan PCA, sistem ini mengelompokkan individu ke dalam klaster risiko, membantu dalam pemahaman dan pencegahan lebih dini terhadap penyakit diabetes.</p>
    """, unsafe_allow_html=True)

    st.markdown("""
<div class="section-title">Fitur Utama Aplikasi</div>
<div class="feature-grid">
    <div class="feature-box">
        <h4>📁 Upload Dataset</h4>
        <p>Unggah file CSV hingga 200MB untuk langsung dianalisis secara otomatis.</p>
    </div>
    <div class="feature-box">
        <h4>🔍 Visualisasi Klaster</h4>
        <p>Melihat persebaran pola gaya hidup berdasarkan hasil PCA dan clustering KMeans.</p>
    </div>
    <div class="feature-box">
        <h4>📊 Distribusi Risiko</h4>
        <p>Grafik batang persentase diabetes dan tidak diabetes per klaster.</p>
    </div>
    <div class="feature-box">
        <h4>📌 Profil Klaster</h4>
        <p>Tabel interaktif yang menunjukkan rata-rata fitur gaya hidup tiap klaster.</p>
    </div>
    <div class="feature-box">
        <h4>📥 Ekspor Hasil</h4>
        <p>Simpan analisis dalam format Excel untuk dokumentasi atau laporan.</p>
    </div>
    <div class="feature-box">
        <h4>📖 Edukasi Diabetes</h4>
        <p>Informasi kesehatan dan fakta penting tentang pencegahan diabetes.</p>
    </div>
</div>
""", unsafe_allow_html=True)

# =================== TAB 2: ANALISIS ===================
with tabs[1]:
    st.sidebar.image("https://img.icons8.com/?size=100&id=iE3HzBtFt7pe&format=png&color=000000", width=100)
    st.sidebar.header("📂 Upload Dataset")
    uploaded_file = st.sidebar.file_uploader("Unggah file CSV", type=["csv"])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        st.subheader("📋 Pratinjau Dataset")
        st.dataframe(df.head())

        features = ['BMI', 'Smoker', 'HvyAlcoholConsump', 'PhysActivity', 'Fruits', 'Veggies', 'MentHlth']

        if not all(col in df.columns for col in features + ['Diabetes_binary']):
            st.error("❌ Dataset tidak memiliki semua kolom yang diperlukan.")
        else:
            X = df[features]
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)

            kmeans = KMeans(n_clusters=3, random_state=42)
            df['Cluster'] = kmeans.fit_predict(X_scaled)

            pca = PCA(n_components=2)
            X_pca = pca.fit_transform(X_scaled)
            df['PCA1'] = X_pca[:, 0]
            df['PCA2'] = X_pca[:, 1]

            st.subheader("🔍 Visualisasi Klaster")
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.scatterplot(data=df, x='PCA1', y='PCA2', hue='Cluster', palette='Set2', ax=ax)
            st.pyplot(fig)

            st.subheader("📊 Distribusi Risiko Diabetes per Klaster")
            cluster_diabetes_dist = df.groupby(['Cluster', 'Diabetes_binary']).size().unstack(fill_value=0)
            cluster_diabetes_prop = cluster_diabetes_dist.div(cluster_diabetes_dist.sum(axis=1), axis=0)
            cluster_diabetes_percent = cluster_diabetes_prop * 100

            fig2, ax2 = plt.subplots(figsize=(8, 6))
            cluster_diabetes_percent[[1, 0]].plot(kind='bar', stacked=True, color=['salmon', 'skyblue'], ax=ax2)
            ax2.set_title("Distribusi Risiko Diabetes per Klaster")
            st.pyplot(fig2)

            st.subheader("📌 Profil Gaya Hidup per Klaster")
            cluster_profile = df.groupby('Cluster')[features].mean()
            st.dataframe(cluster_profile.style.background_gradient(cmap='Blues'))

            st.subheader("📥 Simpan Hasil Analisis")
            to_export = df[['Cluster', 'Diabetes_binary', 'PCA1', 'PCA2'] + features]
            buffer = BytesIO()
            with pd.ExcelWriter(buffer, engine='xlsxwriter') as writer:
                to_export.to_excel(writer, index=False, sheet_name='Hasil Analisis')
                writer.close()
                excel_data = buffer.getvalue()
            b64 = base64.b64encode(excel_data).decode()
            href = f'<a href="data:application/octet-stream;base64,{b64}" download="hasil_analisis_diabetes.xlsx">📥 Download Excel</a>'
            st.markdown(href, unsafe_allow_html=True)
    else:
        st.info("👈 Silakan upload dataset CSV untuk memulai analisis.")


# # =================== SIDEBAR ===================
# st.sidebar.image("https://img.icons8.com/?size=100&id=NXUq5Jtxfzmn&format=png&color=000000", width=100)
# st.sidebar.header("📂 Upload Dataset")
# uploaded_file = st.sidebar.file_uploader("Unggah file CSV", type=["csv"])

# =================== TAB 3: EDUKASI DIABETES ===================
with tabs[2]:
    st.markdown("<div class='section-title'>Edukasi Interaktif tentang Diabetes</div>", unsafe_allow_html=True)

    st.markdown("""
    **Apa itu Diabetes?**

    Diabetes adalah penyakit kronis yang ditandai dengan kadar gula darah (glukosa) yang tinggi akibat gangguan produksi atau kerja insulin.

    **Jenis Diabetes:**
    - Tipe 1: tubuh tidak menghasilkan insulin
    - Tipe 2: tubuh tidak efektif menggunakan insulin
    - Gestasional: terjadi selama kehamilan
    
    **Gejala Umum:**
    - Sering buang air kecil
    - Rasa haus berlebihan
    - Berat badan menurun drastis
    - Lelah berlebihan

    **Pencegahan:**
    - Olahraga rutin
    - Diet seimbang (hindari gula berlebih)
    - Pemeriksaan rutin kadar gula darah
    """)

    st.success("📌 Tips: Mulailah gaya hidup aktif minimal 30 menit sehari dan hindari makanan olahan berlemak tinggi.")

    if st.checkbox("Lihat Fakta Statistik dari CDC"):
        st.image("assets/diabetes_.webp")
        st.caption("Sumber: CDC 2022 - Statistik Diabetes di Amerika")


# # =================== ANALISIS ===================
# if uploaded_file:
#     df = pd.read_csv(uploaded_file)
#     st.markdown("<div class='section-title'>📋 Pratinjau Dataset</div>", unsafe_allow_html=True)
#     st.dataframe(df.head())

#     features = ['BMI', 'Smoker', 'HvyAlcoholConsump', 'PhysActivity', 'Fruits', 'Veggies', 'MentHlth']

#     if not all(col in df.columns for col in features + ['Diabetes_binary']):
#         st.error("❌ Dataset tidak memiliki semua kolom yang diperlukan.")
#     else:
#         X = df[features]
#         scaler = StandardScaler()
#         X_scaled = scaler.fit_transform(X)

#         kmeans = KMeans(n_clusters=3, random_state=42)
#         df['Cluster'] = kmeans.fit_predict(X_scaled)

#         pca = PCA(n_components=2)
#         X_pca = pca.fit_transform(X_scaled)
#         df['PCA1'] = X_pca[:, 0]
#         df['PCA2'] = X_pca[:, 1]

#         st.markdown("<div class='section-title'>🔍 Visualisasi Klaster</div>", unsafe_allow_html=True)
#         fig, ax = plt.subplots(figsize=(8, 6))
#         sns.scatterplot(data=df, x='PCA1', y='PCA2', hue='Cluster', palette='Set2', ax=ax)
#         ax.set_title("Visualisasi Klaster Berdasarkan Gaya Hidup")
#         st.pyplot(fig)

#         st.markdown("<div class='section-title'>📊 Distribusi Risiko Diabetes per Klaster</div>", unsafe_allow_html=True)
#         cluster_diabetes_dist = df.groupby(['Cluster', 'Diabetes_binary']).size().unstack(fill_value=0)
#         cluster_diabetes_prop = cluster_diabetes_dist.div(cluster_diabetes_dist.sum(axis=1), axis=0)
#         cluster_diabetes_percent = cluster_diabetes_prop * 100

#         fig2, ax2 = plt.subplots(figsize=(8, 6))
#         cluster_diabetes_percent[[1, 0]].plot(kind='bar', stacked=True, color=['salmon', 'skyblue'], ax=ax2)
#         ax2.set_title("Distribusi Risiko Diabetes per Klaster")
#         ax2.set_xlabel("Klaster")
#         ax2.set_ylabel("Persentase (%)")
#         ax2.legend(["Diabetes", "Tidak Diabetes"])
#         st.pyplot(fig2)

#         st.markdown("<div class='section-title'>📌 Profil Rata-rata Gaya Hidup per Klaster</div>", unsafe_allow_html=True)
#         cluster_profile = df.groupby('Cluster')[features].mean()
#         st.dataframe(cluster_profile.style.background_gradient(cmap='Blues'))

#         # Export Excel
#         st.markdown("<div class='section-title'>📥 Simpan Hasil Analisis</div>", unsafe_allow_html=True)
#         to_export = df[['Cluster', 'Diabetes_binary', 'PCA1', 'PCA2'] + features]

#         buffer = BytesIO()
#         with pd.ExcelWriter(buffer, engine='xlsxwriter') as writer:
#             to_export.to_excel(writer, index=False, sheet_name='Hasil Analisis')
#             writer.save()
#             excel_data = buffer.getvalue()

#         b64 = base64.b64encode(excel_data).decode()
#         href = f'<a href="data:application/octet-stream;base64,{b64}" download="hasil_analisis_diabetes.xlsx">📥 Download Excel</a>'
#         st.markdown(href, unsafe_allow_html=True)

# else:
#     st.info("👈 Silakan unggah dataset CSV untuk memulai analisis.")

# =================== FOOTER ===================
st.markdown("""
<hr>
<div class='footer'>
    Dibuat oleh Achmad Dwianto | 2025 © Prediksi Risiko Diabetes
</div>
""", unsafe_allow_html=True)
