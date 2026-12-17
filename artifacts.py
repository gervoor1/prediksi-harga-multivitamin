"""Pemeriksaan kompatibilitas artefak model. Dipakai app.py dan tes."""
import hashlib
import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import features as F

SCHEMA_VERSION = "1.0"
PACKAGES = ["numpy", "pandas", "scikit-learn", "xgboost", "joblib"]


def sha256_file(path, normalize_newlines=False):
    data = Path(path).read_bytes()
    if normalize_newlines:
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def installed_versions():
    out = {}
    for p in PACKAGES:
        try:
            out[p] = version(p)
        except PackageNotFoundError:
            out[p] = None
    return out


def verify(base, info=None, installed=None, python=None):
    """Kembalikan daftar masalah. Daftar kosong berarti artefak cocok dengan lingkungan ini."""
    base = Path(base)
    masalah = []
    if info is None:
        try:
            info = json.loads((base / "info.json").read_text(encoding="utf-8"))
        except Exception as e:  # noqa: BLE001
            return [f"info.json tidak bisa dibaca: {e}"]
    for key in ["schema_version", "feature_version", "features", "model_sha256", "features_sha256",
                "versions", "python", "selection_procedure_validation", "categories", "quantity_range"]:
        if key not in info:
            masalah.append(f"info.json tidak memiliki kunci '{key}'")
    if masalah:
        return masalah
    if info["schema_version"] != SCHEMA_VERSION:
        masalah.append(f"skema info.json {info['schema_version']} != {SCHEMA_VERSION}")
    if info["feature_version"] != F.FEATURE_VERSION:
        masalah.append(f"versi fitur model {info['feature_version']} != features.py {F.FEATURE_VERSION}")
    if info["features"] != F.FEATURE_COLUMNS:
        masalah.append("daftar atau urutan fitur tidak sama dengan features.py")
    if not (base / "model.joblib").exists():
        return masalah + ["model.joblib tidak ditemukan"]
    if sha256_file(base / "model.joblib") != info["model_sha256"]:
        masalah.append("checksum model.joblib tidak cocok dengan info.json (file berubah atau tertukar)")
    if sha256_file(base / "features.py", True) != info["features_sha256"]:
        masalah.append("features.py berbeda dari yang dipakai saat training")
    py = python or platform.python_version()
    if ".".join(py.split(".")[:2]) != ".".join(info["python"].split(".")[:2]):
        masalah.append(f"Python {py} tidak sama dengan training ({info['python']}), versi mayor.minor harus sama")
    now = installed or installed_versions()
    for pkg, ver in info["versions"].items():
        if now.get(pkg) != ver:
            masalah.append(f"{pkg} terpasang {now.get(pkg)}, training memakai {ver}")
    return masalah
