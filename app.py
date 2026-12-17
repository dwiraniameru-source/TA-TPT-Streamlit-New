import json
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Prediksi TPT Kabupaten/Kota Pulau Jawa", layout="wide")
FITUR = ["p0", "rls", "laju_pdrb", "tpak_l", "tpak_p"]
LABEL = {"p0": "Persentase penduduk miskin", "rls": "Rata-rata lama sekolah", "laju_pdrb": "Laju PDRB ADHK",
         "tpak_l": "TPAK laki-laki", "tpak_p": "TPAK perempuan"}


@st.cache_resource
def muat():
    model = joblib.load("hasil/model/model_terbaik.joblib")
    meta = json.load(open("hasil/metadata_model.json"))
    hold = pd.read_csv("hasil/tabel/prediksi_holdout.csv")
    fhold = pd.read_csv("hasil/tabel/dasbor_fitur_holdout.csv")
    shap_h = pd.read_csv("hasil/tabel/shap_holdout.csv")
    f26 = pd.read_csv("hasil/tabel/perkiraan_tpt_2026.csv")
    # Pemeriksaan: model yang dimuat di lingkungan dasbor memberi prediksi yang sama dengan lingkungan pelatihan.
    s1 = np.abs(model.predict(fhold[FITUR]) - fhold["prediksi_pelatihan"]).max()
    s2 = np.abs(model.predict(f26[FITUR]) - f26["perkiraan_tpt_2026"]).max()
    return model, meta, hold, fhold, shap_h, f26, max(s1, s2)


model, meta, hold, fhold, shap_h, f26, selisih = muat()
st.title("Prediksi dan Interpretasi TPT Kabupaten/Kota di Pulau Jawa")
st.caption(f"Model: {meta['model_terbaik']}. Prediksi tahun t + 1 dari lima indikator tahun t.")
if selisih <= 1e-5:  # berkas CSV dibulatkan 6 desimal
    st.success(f"Pemeriksaan model: prediksi sama dengan lingkungan pelatihan (selisih maksimum {selisih:.1e}, sebatas pembulatan berkas).")
else:
    st.error(f"Pemeriksaan model: prediksi berbeda dari lingkungan pelatihan (selisih maksimum {selisih:.3g}).")

mode = st.radio("Tampilan", ["Holdout 2025", "Perkiraan 2026"], horizontal=True)
prov = st.selectbox("Provinsi", sorted(hold["provinsi"].unique()))
sumber = fhold if mode == "Holdout 2025" else f26
wil = st.selectbox("Kabupaten/Kota", sumber.loc[sumber["provinsi"] == prov, "kab_kota"])
baris = sumber.set_index("kab_kota").loc[wil]
prediksi = float(model.predict(baris[FITUR].to_frame().T.astype(float))[0])

k1, k2 = st.columns(2)
if mode == "Holdout 2025":
    k1.metric("TPT prediksi 2025 (%)", f"{prediksi:.2f}")
    k2.metric("TPT aktual 2025 (%)", f"{hold.set_index('kab_kota').loc[wil, 'aktual_2025']:.2f}")
    s = shap_h.set_index("kab_kota").loc[wil]
else:
    k1.metric("Perkiraan TPT 2026 (%)", f"{prediksi:.2f}")
    k2.metric("Indikator tahun", "2025")
    s = f26.set_index("kab_kota").loc[wil]

kontrib = pd.DataFrame({"indikator": [LABEL[c] for c in FITUR],
                        "nilai indikator": [baris[c] for c in FITUR],
                        "nilai SHAP": [s[f"shap_{c}"] for c in FITUR]}).sort_values("nilai SHAP")
st.plotly_chart(px.bar(kontrib, x="nilai SHAP", y="indikator", orientation="h",
                       hover_data=["nilai indikator"],
                       title=f"Kontribusi SHAP terhadap prediksi (nilai dasar {s['nilai_dasar']:.2f})"),
                width="stretch")
st.dataframe(kontrib.set_index("indikator").round(3))
st.caption("Nilai SHAP menunjukkan kontribusi indikator terhadap keluaran model, bukan hubungan sebab-akibat.")
