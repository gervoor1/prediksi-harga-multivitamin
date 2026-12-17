import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import artifacts as A


@pytest.fixture()
def salinan(tmp_path):
    for n in ["model.joblib", "info.json", "features.py"]:
        shutil.copy(ROOT / n, tmp_path / n)
    return tmp_path


def test_artefak_cocok():
    assert A.verify(ROOT) == []


def test_model_diubah(salinan):
    with open(salinan / "model.joblib", "ab") as f:
        f.write(b"x")
    assert any("checksum model" in m for m in A.verify(salinan))


def test_features_diubah(salinan):
    with open(salinan / "features.py", "a") as f:
        f.write("\n# ubah\n")
    assert any("features.py berbeda" in m for m in A.verify(salinan))


def test_newline_windows_tidak_dianggap_beda(salinan):
    teks = (salinan / "features.py").read_bytes().replace(b"\n", b"\r\n")
    (salinan / "features.py").write_bytes(teks)
    assert A.verify(salinan) == []


def test_versi_library_beda():
    now = A.installed_versions(); now["scikit-learn"] = "0.0.1"
    assert any("scikit-learn" in m for m in A.verify(ROOT, installed=now))


def test_python_beda():
    assert any("Python" in m for m in A.verify(ROOT, python="3.8.1"))


def test_versi_fitur_dan_skema_beda(salinan):
    info = json.loads((salinan / "info.json").read_text())
    info["feature_version"] = "0.0"; info["schema_version"] = "0"
    m = A.verify(salinan, info=info)
    assert any("versi fitur" in x for x in m) and any("skema" in x for x in m)


def test_info_tidak_lengkap(salinan):
    info = json.loads((salinan / "info.json").read_text()); info.pop("model_sha256")
    assert any("model_sha256" in x for x in A.verify(salinan, info=info))
