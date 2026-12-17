# Prediksi Harga Multivitamin (Regresi, KDD)

Target: **median harga (USD)** satu produk dan ukuran kemasan, 13 Juli - 10 Agustus 2026. Bukan peramalan harga.
Akurasi model rendah (R² validasi negatif). Baca `LAPORAN_FINAL_AUDIT.md` sebelum memakai hasilnya.

## Isi paket
`app.py` aplikasi Streamlit, `features.py` satu-satunya aturan fitur, `artifacts.py` pemeriksa kompatibilitas,
`model.joblib` + `info.json` model dan metadatanya, `data_bersih.csv`, `hasil_model_final.csv`, file `audit_*.csv`,
`tests/`, `requirements.txt`, notebook training.

## Menjalankan aplikasi (Python 3.13, samakan mayor.minor dengan `info.json`)
Windows:

    py -3.13 -m venv venv
    venv\Scripts\activate
    pip install -r requirements.txt
    streamlit run app.py

Linux/macOS:

    python3.13 -m venv venv
    source venv/bin/activate
    pip install -r requirements.txt
    streamlit run app.py

Aplikasi **menolak berjalan** jika versi Python/library, versi fitur, `features.py`, atau checksum `model.joblib`
berbeda dari saat training. Itu disengaja: pasang versi yang tertera di `requirements.txt`.

## Tes
    python -m pytest -q tests
Uji klik browser (opsional): `pip install playwright`, lalu set `CHROME_PATH` ke Chrome/Chromium yang terpasang
(atau `playwright install chromium`). Tanpa browser, uji itu dilewati (skipped).

## Melatih ulang
Buka `KDD_Regresi_Harga_Multivitamin_FINAL.ipynb`. Kaggle: *Add Input* CSV lalu *Run All* (sekitar 30-40 menit pada 2 core).
Lokal: letakkan CSV sejajar dengan notebook, pasang `jupyter matplotlib seaborn`.
Setelah training, jangan mencampur `model.joblib` dengan `features.py`/`info.json` dari proses lain.

## Tampilan Rupiah

Harga pada antarmuka dikonversi dari USD ke Rupiah menggunakan kurs referensi 1 USD = Rp18.417 (17 Desember 2026). Model dan target pelatihan tetap disimpan dalam USD; konversi dilakukan pada lapisan tampilan agar artefak model tidak berubah. MAE/RMSE ditampilkan dalam Rupiah, sedangkan R², MAPE, WAPE, dan MdAPE tidak berubah karena bersifat tanpa satuan.

Catatan: perubahan mata uang tidak meningkatkan akurasi model. Evaluasi saat ini masih menunjukkan MAE sekitar Rp211.808 dan R² -0,13 pada kurs tampilan tersebut. Peningkatan akurasi memerlukan data produk yang lebih banyak dan fitur produk yang lebih informatif.
