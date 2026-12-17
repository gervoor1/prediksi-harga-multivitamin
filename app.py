import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from streamlit_option_menu import option_menu

from artifacts import verify
from features import (AUDIENCE, BRANDS, FEATURE_COLUMNS, FLAGS, FORMS, UNKNOWN, build_features,
                      validate_features)
from format_currency import USD_TO_IDR, RATE_DATE, idr, rupiah

BASE = Path(__file__).resolve().parent
LABELS = {"is_methylated": "Methylated", "is_organic": "Organic", "is_vegan": "Vegan", "is_50plus": "Usia 50+",
          "has_omega3": "Omega-3", "has_iron": "Zat besi", "is_bariatric": "Bariatric",
          "is_sugar_free": "Sugar free"}
MENUS = ["Beranda", "Data", "Perbandingan Model", "Prediksi Harga", "Informasi Model", "Keterbatasan Prediksi"]
RARE = 2  # kategori dengan <= 2 produk di data latih dianggap jarang

st.set_page_config(page_title="Prediksi Harga Multivitamin", page_icon="💊", layout="wide")

try:
    info = json.loads((BASE / "info.json").read_text(encoding="utf-8"))
except Exception as exc:  # noqa: BLE001
    st.error(f"info.json tidak bisa dibaca: {exc}")
    st.stop()

problems = verify(BASE, info)
if problems:
    st.error("Artefak model tidak cocok dengan lingkungan ini, aplikasi dihentikan agar tidak memberi prediksi salah:")
    for p in problems:
        st.write("- " + p)
    st.stop()


@st.cache_resource
def load_model():
    return joblib.load(BASE / "model.joblib")


@st.cache_data
def load_files():
    return pd.read_csv(BASE / "data_bersih.csv"), pd.read_csv(BASE / "hasil_model_final.csv")


model = load_model()
data, results = load_files()
features = build_features(data.assign(quantity_value=data["quantity"].fillna(0)))
ev = info["selection_procedure_validation"]
fcv = info["final_model_selection_cv"]

with st.sidebar:
    menu = option_menu("Menu", MENUS, default_index=0,
                       icons=["house", "table", "bar-chart", "calculator", "info-circle", "exclamation-triangle"])

if menu == "Beranda":
    st.title("💊 Prediksi Harga Multivitamin")
    st.write("Perkiraan **median harga** satu produk dan ukuran kemasan dalam Rupiah (IDR), metodologi KDD.")
    st.caption(f"Konversi tampilan: 1 USD = Rp{USD_TO_IDR:,.0f} (kurs referensi {RATE_DATE}). Model tetap mempelajari harga sumber dalam USD.")
    a, b, c = st.columns(3)
    a.metric("Model yang dipakai", info["model"])
    b.metric("MAE prosedur seleksi", rupiah(ev["MAE"]))
    c.metric("R² prosedur seleksi", f"{ev['R2']:.2f}")
    st.caption("Angka validasi adalah estimasi untuk **prosedur memilih model** pada produk baru (nested grouped CV), "
               "bukan ukuran khusus model yang dipakai. Model yang dipakai belum punya estimasi independen sendiri.")
    st.warning("Akurasi rendah. Pakai hasilnya sebagai gambaran kasar, bukan acuan harga.")

elif menu == "Data":
    st.title("Data Bersih")
    tampil = data.copy()
    tampil["price"] = tampil["price"].map(idr).round(0).astype("int64")
    tampil = tampil.rename(columns={"price": "median_price_idr"})
    st.dataframe(tampil, width="stretch", hide_index=True)
    kolom = st.selectbox("Median harga (Rp) berdasarkan", ["form", "audience", "brand"])
    grafik = data.assign(price_idr=data["price"] * USD_TO_IDR)
    st.bar_chart(grafik.groupby(features[kolom])["price_idr"].median())

elif menu == "Perbandingan Model":
    st.title("Perbandingan Model")
    st.caption("Baris 'Prosedur seleksi (nested)' adalah estimasi yang sah. Baris lain bersifat deskriptif.")
    hasil_tampil = results.copy()
    for c in ["MAE", "RMSE", "MAE_std"]:
        if c in hasil_tampil.columns:
            hasil_tampil[c] = hasil_tampil[c] * USD_TO_IDR
    hasil_tampil = hasil_tampil.rename(columns={"MAE": "MAE (Rp)", "RMSE": "RMSE (Rp)", "MAE_std": "MAE_std (Rp)"})
    st.dataframe(hasil_tampil.round(2), width="stretch", hide_index=True)
    metrik = st.selectbox("Metrik", ["MAE (Rp)", "RMSE (Rp)", "R2", "MAPE", "WAPE", "MdAPE"])
    grafik_hasil = hasil_tampil if metrik in ["MAE (Rp)", "RMSE (Rp)"] else results
    kolom_metrik = metrik.replace(" (Rp)", "") if metrik in ["MAE (Rp)", "RMSE (Rp)"] else metrik
    st.bar_chart(grafik_hasil.set_index("Model")[metrik if metrik in hasil_tampil.columns else kolom_metrik])

elif menu == "Prediksi Harga":
    st.title("Prediksi Harga")
    with st.form("form_prediksi"):
        a, b = st.columns(2)
        brand = a.selectbox("Merek", list(BRANDS) + [UNKNOWN])
        bentuk = a.selectbox("Bentuk sediaan", list(FORMS) + [UNKNOWN])
        target = b.selectbox("Target pengguna", AUDIENCE)
        qty = b.number_input("Jumlah isi (unit)", min_value=1, max_value=1000, value=120, step=10)
        no_qty = b.checkbox("Jumlah isi tidak diketahui")
        cols = st.columns(4)
        flags = {k: int(cols[i % 4].checkbox(LABELS[k])) for i, k in enumerate(FLAGS)}
        submit = st.form_submit_button("Prediksi")

    if submit:
        row = {"quantity": np.nan if no_qty else float(qty), **flags,
               "brand": brand, "form": bentuk, "audience": target}
        X = validate_features(pd.DataFrame([row])[FEATURE_COLUMNS])
        harga = float(model.predict(X)[0])
        if not np.isfinite(harga) or harga <= 0:
            st.error("Model tidak menghasilkan harga yang valid untuk input ini.")
            st.stop()
        counts = info["category_counts"]
        notes = []
        for kolom, nilai, nama in [("brand", brand, "Merek"), ("form", bentuk, "Bentuk sediaan"),
                                   ("audience", target, "Target pengguna")]:
            n = counts[kolom].get(nilai, 0)
            if n == 0:
                notes.append(f"{nama} '{nilai}' tidak ada di data latih. Pengaruhnya tidak dipelajari model.")
            elif n <= RARE:
                notes.append(f"{nama} '{nilai}' hanya ada pada {n} produk di data latih (jarang).")
        lo, hi = info["quantity_range"]
        if no_qty:
            notes.append("Jumlah isi kosong diisi otomatis oleh pipeline, ketidakpastian lebih besar.")
        elif not lo <= qty <= hi:
            notes.append(f"Jumlah isi di luar rentang data latih ({lo:.0f} sampai {hi:.0f}).")
        sama = (features["brand"] == brand) & (features["form"] == bentuk) & (features["audience"] == target)
        if not sama.any():
            notes.append("Kombinasi merek, bentuk, dan target ini tidak pernah muncul di data latih.")
        st.success(f"Perkiraan median harga: sekitar {rupiah(harga)}")
        if notes:
            st.warning("Input di luar kebiasaan data latih, perkiraan kurang dapat dipercaya:")
            for n in notes:
                st.write("- " + n)
        st.caption(f"Kesalahan tipikal model sekitar ±{rupiah(ev['MAE'])} (rata-rata seluruh produk, bukan batas untuk produk "
                   f"ini). Produk mahal cenderung diprediksi jauh terlalu rendah. Data: {info['period']}.")

elif menu == "Informasi Model":
    st.title("Informasi Model")
    st.subheader("Validasi prosedur seleksi (independen, nested grouped CV)")
    ev_idr = {k: (idr(v) if k in ["MAE", "RMSE", "MAE_std"] else v) for k, v in ev.items()}
    baseline_idr = {k: (idr(v) if k in ["MAE", "RMSE", "MAE_std"] else v) for k, v in info["selection_procedure_baseline"].items()}
    ci_idr = dict(info["selection_procedure_ci"])
    ci_idr["MAE_seleksi_ci95"] = [idr(v) for v in ci_idr["MAE_seleksi_ci95"]]
    ci_idr["selisih_baseline_minus_seleksi_ci95"] = [idr(v) for v in ci_idr["selisih_baseline_minus_seleksi_ci95"]]
    st.caption(f"MAE/RMSE dan interval dalam Rupiah dengan kurs 1 USD = Rp{USD_TO_IDR:,.0f}. R², MAPE, WAPE, dan MdAPE tidak berubah.")
    st.json({"estimasi (IDR)": ev_idr, "baseline (IDR)": baseline_idr,
             "interval_bootstrap (IDR)": ci_idr, "keterangan": info["selection_procedure_note"]})
    st.subheader("CV konfigurasi model final (tidak independen)")
    fcv_idr = {k: (idr(v) if k in ["MAE", "RMSE"] else v) for k, v in fcv.items()}
    st.json({"hasil (IDR untuk MAE/RMSE)": fcv_idr, "keterangan": info["final_model_note"]})
    st.subheader("Metadata artefak")
    st.json({k: v for k, v in info.items() if k not in {"selection_procedure_validation", "final_model_selection_cv"}})

else:
    st.title("Keterbatasan Prediksi")
    st.markdown(f"""
- Tampilan harga dikonversi dari USD ke Rupiah menggunakan kurs referensi 1 USD = Rp{USD_TO_IDR:,.0f} ({RATE_DATE}).
- Hanya **{info['n_entities']} produk/ukuran** dari {info['n_raw']:,} catatan berulang.
- Data hanya periode **{info['period']}**. Ini bukan peramalan harga masa depan.
- Dosis, komposisi, rating, dan ongkos produksi tidak tersedia.
- R² prosedur seleksi **{ev['R2']:.2f}**: sebagian besar variasi harga belum terjelaskan.
- Produk mahal cenderung diprediksi terlalu rendah; merek baru tidak bisa dinilai dengan baik.
- Model yang dipakai belum punya estimasi performa independen sendiri.
""")
