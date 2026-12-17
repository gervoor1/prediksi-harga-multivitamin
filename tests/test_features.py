import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import features as f


def test_produk_biasa():
    n = "Nature Made Mens Multivitamin Gummies with Omega-3, 150 Count"
    assert (f.get_brand(n), f.get_form(n), f.get_audience(n)) == ("Nature Made", "Gummy", "Pria")
    assert f.parse_quantity(n) == 150


def test_tanpa_merek_dan_kategori_tak_dikenal():
    assert f.get_brand("Daily Powder Mix") == f.UNKNOWN
    assert f.get_form("Daily Powder Mix") == f.UNKNOWN


def test_tanpa_quantity():
    assert np.isnan(f.parse_quantity("Kids Gummies, 45-90 Days Supply, 2 Gummies Daily, 30 Count, 60 Count"))
    assert np.isnan(f.parse_quantity("Men's Multivitamin, 75-Day Supply"))


@pytest.mark.parametrize("teks,hasil", [("60 cts", 60), ("Vitamin 2 x 60 tablets", 120), ("2 × 60 ct", 120),
                                        ("100 Count (Pack of 2)", 200), ("1,000 tablets", 1000)])
def test_multipack_dan_tanda_baca(teks, hasil):
    assert f.parse_quantity(teks) == hasil


def test_merek_mirip():
    assert f.get_brand("Nature's Way Alive!") == "Nature's Way"
    assert f.get_brand("Nature’s Bounty Men") == "Nature's Bounty"
    assert f.get_brand("Jolly gummies") == f.UNKNOWN
    assert f.get_brand("ProCare Health Core-18 Bariatric") == "ProCare"


def test_audience_campuran():
    assert f.get_audience("for Women and Men") == "Umum"
    assert f.get_audience("Kids & Teens Gummies") == "Anak-Remaja"
    assert f.get_audience("Kids Gummies") == "Anak"
    assert f.get_audience("Teen Boys Gummies") == "Remaja"


def test_klaim():
    df = pd.DataFrame({"product_name": ["Methyl Multi Without Iron", "Omega-6 blend", "with Iron, Omega 3",
                                         "Multi without added iron", "Iron-free formula", "No Iron Multi"],
                       "quantity_value": [60] * 6})
    X = f.build_features(df)
    assert X.has_iron.tolist() == [0, 0, 1, 0, 0, 0]
    assert X.has_omega3.tolist() == [0, 0, 1, 0, 0, 0]


def test_kontrak_fitur():
    X = f.build_features(pd.DataFrame({"product_name": ["ABC"], "quantity_value": [0]}))
    assert list(X.columns) == f.FEATURE_COLUMNS
    assert np.isnan(X.quantity[0])
    with pytest.raises(ValueError):
        f.validate_features(X[X.columns[::-1]])
    with pytest.raises(ValueError):
        f.validate_features(X.assign(quantity=-1.0))
