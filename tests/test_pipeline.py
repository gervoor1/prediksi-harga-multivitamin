import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import features as f

INFO = json.loads((ROOT / "info.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def model():
    return joblib.load(ROOT / "model.joblib")


def contoh(**ubah):
    row = {"quantity": 120.0, **{k: 0 for k in f.FLAGS}, "brand": "Nature Made", "form": "Gummy", "audience": "Umum"}
    row.update(ubah)
    return f.validate_features(pd.DataFrame([row])[f.FEATURE_COLUMNS])


@pytest.mark.parametrize("ubah", [{}, {"quantity": np.nan}, {"brand": "Merek Baru"}, {"form": f.UNKNOWN},
                                  {"audience": "Remaja"}, {"quantity": 1.0}, {"quantity": 1000.0}])
def test_prediksi_finite(model, ubah):
    y = model.predict(contoh(**ubah))
    assert y.shape == (1,) and np.isfinite(y).all() and (y > 0).all()


def test_kontrak_model(model):
    assert INFO["features"] == f.FEATURE_COLUMNS
    assert list(model.regressor_.feature_names_in_ if hasattr(model, "regressor_")
                else model.feature_names_in_) == f.FEATURE_COLUMNS


def test_serialisasi(model, tmp_path):
    joblib.dump(model, tmp_path / "m.joblib")
    ulang = joblib.load(tmp_path / "m.joblib")
    assert np.allclose(model.predict(contoh()), ulang.predict(contoh()))


def test_fit_predict_dari_data_bersih(model):
    from sklearn.base import clone
    d = pd.read_csv(ROOT / "data_bersih.csv")
    X = f.build_features(d.assign(quantity_value=d.quantity.fillna(0)))
    m = clone(model).fit(X, d.price)
    assert np.allclose(m.predict(X), model.predict(X), rtol=1e-6)


@pytest.mark.parametrize("menu", ["Beranda", "Data", "Perbandingan Model", "Prediksi Harga",
                                  "Informasi Model", "Keterbatasan Prediksi"])
def test_streamlit(menu, tmp_path):
    pytest.importorskip("streamlit_option_menu")
    from streamlit.testing.v1 import AppTest
    src = (ROOT / "app.py").read_text(encoding="utf-8")
    src = src.replace('if menu == "Beranda":', f'menu = "{menu}"\nif menu == "Beranda":')
    src = src.replace("Path(__file__).resolve().parent", f"Path({str(ROOT)!r})")
    at = AppTest.from_string(src, default_timeout=60).run()
    assert not at.exception
    if menu == "Prediksi Harga":
        at.button[0].click().run()
        assert not at.exception and at.success
