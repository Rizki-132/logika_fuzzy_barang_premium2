import streamlit as st
import numpy as np
import skfuzzy as fuzz
from skfuzzy import control as ctrl
import pandas as pd
import matplotlib.pyplot as plt

st.set_page_config(page_title="Fuzzy Mamdani - Produk Premium", layout="wide")

# ==========================================
# 1. SETUP MODEL FUZZY MAMDANI (3 KATEGORI, RENTANG 35-50)
# ==========================================
ATURAN_DEFAULT = [
    ("R1", "Rendah", "Rendah", "Rendah", 1.00),
    ("R2", "Rendah", "Sedang", "Rendah", 0.90),
    ("R3", "Rendah", "Tinggi", "Sedang", 0.85),
    ("R4", "Sedang", "Rendah", "Sedang", 0.85),
    ("R5", "Sedang", "Sedang", "Sedang", 1.00),
    ("R6", "Sedang", "Tinggi", "Sedang", 1.00),
    ("R7", "Tinggi", "Rendah", "Sedang", 0.90),
    ("R8", "Tinggi", "Sedang", "Tinggi", 1.00),
    ("R9", "Tinggi", "Tinggi", "Tinggi", 1.00),
]

@st.cache_resource
def bangun_sistem_fuzzy(daftar_aturan):
    x1 = ctrl.Antecedent(np.arange(35, 50.1, 0.1), 'gaya_hidup_sehat')
    x2 = ctrl.Antecedent(np.arange(35, 50.1, 0.1), 'multiplier_ekonomi')
    y  = ctrl.Consequent(np.arange(35, 50.1, 0.1), 'permintaan_premium')

    # Parameter segitiga disesuaikan dengan titik pusat dataset (37.33, 43.00, 47.67)
    for var in [x1, x2]:
        var['Rendah'] = fuzz.trimf(var.universe, [35, 35, 41])
        var['Sedang'] = fuzz.trimf(var.universe, [39, 42.5, 46])
        var['Tinggi'] = fuzz.trimf(var.universe, [44, 50, 50])

    y['Rendah'] = fuzz.trimf(y.universe, [35, 35, 42])
    y['Sedang'] = fuzz.trimf(y.universe, [38, 43, 48])
    y['Tinggi'] = fuzz.trimf(y.universe, [43, 50, 50])

    rules = []
    for _, ant1, ant2, cons, bobot in daftar_aturan:
        r = ctrl.Rule(x1[ant1] & x2[ant2], y[cons])
        r.weight = float(bobot)
        rules.append(r)

    system = ctrl.ControlSystem(rules)
    return system, x1, x2, y

system, x1, x2, y = bangun_sistem_fuzzy(ATURAN_DEFAULT)

def hitung_fuzzy(val_x1, val_x2, custom_system=system):
    sim = ctrl.ControlSystemSimulation(custom_system)
    sim.input['gaya_hidup_sehat'] = float(np.clip(val_x1, 35.0, 50.0))
    sim.input['multiplier_ekonomi'] = float(np.clip(val_x2, 35.0, 50.0))
    sim.compute()
    return sim, sim.output['permintaan_premium']

def tentukan_kategori(nilai):
    if nilai < 40.0:
        return "Rendah"
    elif nilai < 45.5:
        return "Sedang"
    else:
        return "Tinggi"

# ==========================================
# 2. ANTARMUKA STREAMLIT
# ==========================================
st.title("Pemodelan Logika Fuzzy Mamdani: Permintaan Produk Premium")
st.caption("Input X1: Gaya Hidup Sehat | Input X2: Multiplier Ekonomi | Output Y: Permintaan Produk Premium (Skala 35 – 50)")

tab1, tab2, tab3 = st.tabs([
    "📈 Struktur Model & Grafik 3D",
    "🎛️ Simulasi Manual (1 Data)",
    "📂 Upload Dataset Excel / Input Banyak"
])

# ------------------------------------------
# TAB 1: KURVA KEANGGOTAAN, ATURAN & SURFACE 3D
# ------------------------------------------
with tab1:
    st.subheader("1. Kurva Fungsi Keanggotaan (Membership Functions)")
    fig_mf, axes = plt.subplots(1, 3, figsize=(15, 4))
    variabel_list = [
        (x1, 'Gaya Hidup Sehat (X1)'),
        (x2, 'Multiplier Ekonomi (X2)'),
        (y,  'Permintaan Produk Premium (Y)')
    ]
    warna_kat = {'Rendah': '#d9534f', 'Sedang': '#f0ad4e', 'Tinggi': '#5cb85c'}

    for ax, (var, judul) in zip(axes, variabel_list):
        for cat in ['Rendah', 'Sedang', 'Tinggi']:
            ax.plot(var.universe, var[cat].mf, linewidth=2.2, color=warna_kat[cat], label=cat)
        ax.set_title(judul)
        ax.set_xlabel('Skor')
        ax.set_ylabel('Derajat Keanggotaan')
        ax.grid(True, linestyle='--', alpha=0.4)
        ax.legend(loc='upper right')
    plt.tight_layout()
    st.pyplot(fig_mf)
    plt.close(fig_mf)

    col_rule, col_3d = st.columns([1, 1.3])
    with col_rule:
        st.subheader("2. Basis Aturan (Rule Base R1–R9)")
        df_rule_view = pd.DataFrame(
            ATURAN_DEFAULT,
            columns=["Kode", "IF X1 (Gaya Hidup)", "AND X2 (Ekonomi)", "THEN Y (Permintaan)", "Bobot"]
        )
        st.dataframe(df_rule_view, use_container_width=True, hide_index=True)

    with col_3d:
        st.subheader("3. Permukaan Keputusan 3D (Control Surface)")
        grid_vals = np.linspace(35, 50, 20)
        X1_g, X2_g = np.meshgrid(grid_vals, grid_vals)
        Y_g = np.zeros_like(X1_g)
        for i in range(len(grid_vals)):
            for j in range(len(grid_vals)):
                _, Y_g[i, j] = hitung_fuzzy(X1_g[i, j], X2_g[i, j])

        fig_3d = plt.figure(figsize=(7, 5))
        ax_3d = fig_3d.add_subplot(111, projection='3d')
        surf = ax_3d.plot_surface(X1_g, X2_g, Y_g, cmap='viridis', edgecolor='none', alpha=0.9)
        ax_3d.set_xlabel('Gaya Hidup Sehat (X1)')
        ax_3d.set_ylabel('Multiplier Ekonomi (X2)')
        ax_3d.set_zlabel('Permintaan (Y)')
        fig_3d.colorbar(surf, shrink=0.5, aspect=10, label='Skor Y')
        st.pyplot(fig_3d)
        plt.close(fig_3d)

# ------------------------------------------
# TAB 2: SIMULASI MANUAL TUNGGAL
# ------------------------------------------
with tab2:
    col1, col2 = st.columns([1, 2])
    with col1:
        val_x1 = st.slider("Input X1: Skor Gaya Hidup Sehat", 35.0, 50.0, 43.0, 0.5)
        st.caption(f"Kategori X1: **{tentukan_kategori(val_x1)}**")

        val_x2 = st.slider("Input X2: Skor Multiplier Ekonomi", 35.0, 50.0, 42.0, 0.5)
        st.caption(f"Kategori X2: **{tentukan_kategori(val_x2)}**")

        sim_tunggal, hasil_y = hitung_fuzzy(val_x1, val_x2)
        st.metric("Hasil Prediksi Fuzzy (Y)", f"{hasil_y:.2f}", delta=tentukan_kategori(hasil_y))

    with col2:
        st.subheader("Grafik Proses Defuzzifikasi (Centroid)")
        y.view(sim=sim_tunggal)
        fig_def = plt.gcf()
        plt.title(f"Defuzzifikasi: Y = {hasil_y:.2f} ({tentukan_kategori(hasil_y)})")
        st.pyplot(fig_def)
        plt.close(fig_def)

# ------------------------------------------
# TAB 3: DATASET EXCEL / INPUT BANYAK
# ------------------------------------------
with tab3:
    sumber = st.radio(
        "Pilih sumber data:",
        ["Unggah File Excel/CSV Dataset", "Input Manual Banyak Baris (Tabel)"],
        horizontal=True
    )

    df_hasil = None
    ada_aktual = False

    if sumber == "Unggah File Excel/CSV Dataset":
        file_up = st.file_uploader(
            "Unggah file Hasil_Fuzzy_Mamdani_Gaya_Hidup_Sehat.xlsx atau file lain",
            type=['xlsx', 'csv']
        )
        if file_up is not None:
            if file_up.name.endswith('.xlsx'):
                xls = pd.ExcelFile(file_up)
                sheet_pilih = 'Hasil Fuzzy Mamdani' if 'Hasil Fuzzy Mamdani' in xls.sheet_names else xls.sheet_names[0]
                df_raw = pd.read_excel(xls, sheet_name=sheet_pilih)
            else:
                df_raw = pd.read_csv(file_up)

            df_raw.columns = df_raw.columns.str.strip()

            # Mendeteksi nama kolom dari template Excel Anda atau format umum X1/X2
            kol_x1 = 'IF Skor Gaya Hidup Sehat (X1)' if 'IF Skor Gaya Hidup Sehat (X1)' in df_raw.columns else 'X1'
            kol_x2 = 'AND Skor Multiplier Ekonomi (X2)' if 'AND Skor Multiplier Ekonomi (X2)' in df_raw.columns else 'X2'

            if kol_x1 not in df_raw.columns or kol_x2 not in df_raw.columns:
                st.error(f"Kolom input tidak ditemukan. Kolom terbaca: {list(df_raw.columns)}")
            else:
                # Filter hanya baris data numerik valid (mengabaikan baris ringkasan di bawah Excel)
                df_raw[kol_x1] = pd.to_numeric(df_raw[kol_x1], errors='coerce')
                df_raw[kol_x2] = pd.to_numeric(df_raw[kol_x2], errors='coerce')
                df_clean = df_raw.dropna(subset=[kol_x1, kol_x2]).copy()

                pred_y, pred_kat = [], []
                for _, r in df_clean.iterrows():
                    _, val = hitung_fuzzy(r[kol_x1], r[kol_x2])
                    pred_y.append(round(val, 2))
                    pred_kat.append(tentukan_kategori(val))

                df_clean['Prediksi_Model_Python (Y)'] = pred_y
                df_clean['Kategori_Model_Python'] = pred_kat
                df_clean['_X1_num'] = df_clean[kol_x1]
                df_clean['_X2_num'] = df_clean[kol_x2]

                if 'Skor Aktual (Y)' in df_clean.columns:
                    df_clean['Skor Aktual (Y)'] = pd.to_numeric(df_clean['Skor Aktual (Y)'], errors='coerce')
                    ada_aktual = True

                df_hasil = df_clean
    else:
        st.write("Edit angka pada sel atau klik baris `+` di bawah tabel untuk menambah responden:")
        df_template = pd.DataFrame({
            "Responden": ["Resp. 1", "Resp. 2", "Resp. 3", "Resp. 4", "Resp. 5"],
            "X1 (Gaya Hidup Sehat)": [36.0, 41.0, 43.0, 47.0, 50.0],
            "X2 (Multiplier Ekonomi)": [37.0, 38.0, 42.0, 44.0, 48.0],
        })
        df_edit = st.data_editor(df_template, num_rows="dynamic", use_container_width=True)
        df_edit = df_edit.dropna(subset=["X1 (Gaya Hidup Sehat)", "X2 (Multiplier Ekonomi)"]).copy()

        if not df_edit.empty:
            pred_y, pred_kat = [], []
            for _, r in df_edit.iterrows():
                _, val = hitung_fuzzy(r["X1 (Gaya Hidup Sehat)"], r["X2 (Multiplier Ekonomi)"])
                pred_y.append(round(val, 2))
                pred_kat.append(tentukan_kategori(val))

            df_edit['Prediksi_Model_Python (Y)'] = pred_y
            df_edit['Kategori_Model_Python'] = pred_kat
            df_edit['_X1_num'] = df_edit["X1 (Gaya Hidup Sehat)"]
            df_edit['_X2_num'] = df_edit["X2 (Multiplier Ekonomi)"]
            df_hasil = df_edit

    if df_hasil is not None and not df_hasil.empty:
        if ada_aktual:
            mae = np.mean(np.abs(df_hasil['Prediksi_Model_Python (Y)'] - df_hasil['Skor Aktual (Y)']))
            rmse = np.sqrt(np.mean((df_hasil['Prediksi_Model_Python (Y)'] - df_hasil['Skor Aktual (Y)']) ** 2))
            m1, m2, m3 = st.columns(3)
            m1.metric("Jumlah Responden Valid", f"{len(df_hasil)} Data")
            m2.metric("MAE (vs Skor Aktual)", f"{mae:.2f}")
            m3.metric("RMSE (vs Skor Aktual)", f"{rmse:.2f}")

        st.subheader("Tabel Hasil Pemodelan")
        kolom_tampil = [c for c in df_hasil.columns if not c.startswith('_')]
        st.dataframe(df_hasil[kolom_tampil], use_container_width=True, hide_index=True)

        st.subheader("Visualisasi Sebaran & Distribusi Kategori")
        fig_b, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))

        sc = ax1.scatter(
            df_hasil['_X1_num'], df_hasil['_X2_num'],
            c=df_hasil['Prediksi_Model_Python (Y)'], cmap='viridis', s=90, edgecolors='k'
        )
        ax1.set_title('Sebaran Responden (X1 vs X2)')
        ax1.set_xlabel('Gaya Hidup Sehat (X1)')
        ax1.set_ylabel('Multiplier Ekonomi (X2)')
        ax1.grid(True, linestyle='--', alpha=0.4)
        plt.colorbar(sc, ax=ax1, label='Prediksi Y')

        urutan = ["Rendah", "Sedang", "Tinggi"]
        counts = df_hasil['Kategori_Model_Python'].value_counts().reindex(urutan, fill_value=0)
        bars = ax2.bar(counts.index, counts.values, color=['#d9534f', '#f0ad4e', '#5cb85c'])
        ax2.set_title('Distribusi Kategori Permintaan Produk Premium')
        ax2.set_ylabel('Jumlah Responden')
        for b in bars:
            h = b.get_height()
            ax2.text(b.get_x() + b.get_width()/2, h + 0.2, str(int(h)), ha='center', fontweight='bold')

        plt.tight_layout()
        st.pyplot(fig_b)
        plt.close(fig_b)

        if ada_aktual:
            st.subheader("Grafik Perbandingan Prediksi Fuzzy vs Skor Aktual per Responden")
            fig_cmp, ax_cmp = plt.subplots(figsize=(13, 4))
            idx_x = np.arange(len(df_hasil))
            ax_cmp.plot(idx_x, df_hasil['Skor Aktual (Y)'], marker='o', linewidth=2, label='Skor Aktual (Y)')
            ax_cmp.plot(idx_x, df_hasil['Prediksi_Model_Python (Y)'], marker='s', linestyle='--', linewidth=2, label='Prediksi Fuzzy Mamdani (Y)')
            ax_cmp.set_xticks(idx_x)
            ax_cmp.set_xticklabels(df_hasil['Responden'], rotation=45, ha='right', fontsize=8)
            ax_cmp.set_ylabel('Skor Permintaan (Y)')
            ax_cmp.set_title('Perbandingan Skor Aktual vs Prediksi Fuzzy Mamdani')
            ax_cmp.grid(True, linestyle='--', alpha=0.4)
            ax_cmp.legend()
            plt.tight_layout()
            st.pyplot(fig_cmp)
            plt.close(fig_cmp)