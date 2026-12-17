"""Satu-satunya sumber aturan ekstraksi fitur (dipakai notebook, app, dan tes)."""
import re
import unicodedata

import numpy as np
import pandas as pd

FEATURE_VERSION = "3.1"

# merek -> pola alias (diterapkan pada teks ternormalisasi, huruf kecil)
BRANDS = {
    "21st Century": r"21st century", "ALLMAX": r"allmax", "ANDREW LESSMAN": r"andrew lessman",
    "Amazon Basics": r"amazon basics|solimo", "BIOTICS": r"biotics research", "BariatricPal": r"bariatricpal",
    "Bronson": r"bronson", "Built by Nature": r"built by nature", "Centrum": r"centrum", "Codeage": r"codeage",
    "Core": r"core-\d+", "Envycure": r"envycure", "GNC": r"gnc", "GeriCare": r"gericare", "Klean": r"klean",
    "L'il Critters": r"l'il critters|lil critters", "Lifeable": r"lifeable", "MARYRUTH": r"mary ?ruth'?s?",
    "Micro Ingredients": r"micro ingredients", "Nature Made": r"nature made", "Nature's Bounty": r"nature'?s bounty",
    "Nature's Way": r"nature'?s way", "New Chapter": r"new chapter", "Nextdia": r"nextdia",
    "Nordic Naturals": r"nordic naturals", "Nutricost": r"nutricost", "OLLY": r"olly",
    "ProCare": r"procare", "Pure Encapsulations": r"pure encapsulations", "Pure Therapro": r"pure therapro",
    "Rainbow Light": r"rainbow light", "SFI Health": r"sfi health|klaire labs", "SHIFAA": r"shifaa",
    "Seltz": r"seltz", "SmartyPants": r"smarty ?pants", "THORNE": r"thorne",
    "The Vitamin Shoppe": r"the vitamin shoppe", "Totaria": r"totaria", "Vitafusion": r"vitafusion",
    "Wonderkid": r"wonderkid", "Zarbee's": r"zarbee'?s",
}
# "Core" (Core-45) dan ProCare Core-18: merek yang muncul paling awal di judul yang dipakai.

FORMS = {"Gummy": r"\bgumm(?:y|ies)\b|\bmultivites\b|\bnordic berries\b", "Softgel": r"\bsoftgels?\b",
         "Capsule": r"\bcapsules?\b", "Caplet": r"\bcaplets?\b", "Tablet": r"\btablets?\b"}

AUDIENCE = ["Umum", "Pria", "Wanita", "Anak", "Remaja", "Anak-Remaja"]

FLAGS = {
    "is_methylated": r"\bmethyl(?:ated|folate|cobalamin)?\b",
    "is_organic": r"\borganic\b",
    "is_vegan": r"\bvegan\b",
    "is_50plus": r"\b50 ?\+|\b50 plus\b|\b55 ?\+|\bsenior\b",
    "has_omega3": r"\bomegas?\b(?![ -]?[69]\b)",
    "has_iron": r"(?<!without )(?<!without added )(?<!no )(?<!no added )(?<!free of )(?<!non-)\biron\b(?![ -]free)",
    "is_bariatric": r"\bbariatric\b",
    "is_sugar_free": r"\bsugar[ -]free\b",
}

NUMERIC = ["quantity"] + list(FLAGS)
CATEGORICAL = ["brand", "form", "audience"]
FEATURE_COLUMNS = NUMERIC + CATEGORICAL
UNKNOWN = "Lainnya"


def normalize_text(text):
    """Unicode NFKC, apostrof seragam, spasi tunggal, huruf kecil."""
    text = unicodedata.normalize("NFKC", str(text))
    text = text.replace("’", "'").replace("‘", "'").replace("×", "x")
    return re.sub(r"\s+", " ", text).strip().lower()


def title_key(name):
    """Judul tanpa tanda baca dan spasi, untuk mendeteksi judul yang terpotong."""
    return re.sub(r"[^a-z0-9]", "", normalize_text(name))


def get_brand(name):
    s = normalize_text(name)
    hits = []
    for brand, pattern in BRANDS.items():
        m = re.search(rf"(?<!\w)(?:{pattern})(?!\w)", s)
        if m:
            hits.append((m.start(), -len(m.group()), brand))
    return min(hits)[2] if hits else UNKNOWN


def get_form(name):
    s = normalize_text(name)
    hits = [(m.start(), label) for label, p in FORMS.items() if (m := re.search(p, s))]
    if not hits:
        return UNKNOWN
    labels = [label for _, label in hits]
    return "Gummy" if "Gummy" in labels else min(hits)[1]


def get_audience(name):
    """Prioritas: kata anak DAN remaja bersamaan -> 'Anak-Remaja'; hanya anak -> 'Anak'; hanya remaja
    (teen/teenager) -> 'Remaja'; selanjutnya wanita/pria; keduanya atau tidak ada -> 'Umum'."""
    s = normalize_text(name)
    anak = bool(re.search(r"\bkids?\b|\bchildren\b|\btoddlers?\b", s))
    remaja = bool(re.search(r"\bteen(?:s|agers?)?\b", s))
    if anak and remaja:
        return "Anak-Remaja"
    if anak:
        return "Anak"
    if remaja:
        return "Remaja"
    women = bool(re.search(r"\bwom[ae]n(?:'?s)?\b|\bfor her\b", s))
    men = bool(re.search(r"\bmen(?:'?s)?\b|\bman's\b|\bfor him\b", s))
    if women == men:
        return "Umum"
    return "Wanita" if women else "Pria"


_UNIT = r"(?:counts?|cts?|tablets?|capsules?|softgels?|caplets?|gumm(?:y|ies)|multivites|multi vitamins)\b"


def parse_quantity(name):
    """Jumlah unit fisik dari judul. Serving dan 'day supply' diabaikan. NaN jika tidak pasti."""
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", normalize_text(name))
    multi = re.search(rf"\b(\d+) ?x ?(\d+) ?-?{_UNIT}", s)
    if multi:
        return float(int(multi.group(1)) * int(multi.group(2)))
    pola = rf"\b(\d+) ?-?(?:(?:small|adult|vegan) )?{_UNIT}(?! (?:daily|per|a day))"
    found = {int(v) for v in re.findall(pola, s) if int(v) >= 10}  # < 10 = dosis harian
    if len(found) != 1:
        return np.nan
    qty = found.pop()
    pack = re.search(r"\bpack of (\d+)\b", s)
    return float(qty * int(pack.group(1))) if pack else float(qty)


def canonical_quantity(df):
    """Kembalikan (quantity, sumber). Nilai dataset dipakai bila > 0, selain itu parsing judul."""
    raw = pd.to_numeric(df["quantity_value"], errors="coerce")
    raw = raw.where(raw > 0)
    parsed = df["product_name"].map(parse_quantity).astype(float)
    qty = raw.fillna(parsed).astype(float)
    source = np.select([raw.notna(), parsed.notna()], ["dataset", "judul"], default="tidak diketahui")
    return qty, pd.Series(source, index=df.index)


def build_features(df):
    """df wajib punya kolom product_name dan quantity_value."""
    names = df["product_name"].astype(str)
    out = pd.DataFrame(index=df.index)
    out["quantity"] = canonical_quantity(df)[0]
    norm = names.map(normalize_text)
    for col, pattern in FLAGS.items():
        out[col] = norm.str.contains(pattern, regex=True).astype(int)
    out["brand"] = names.map(get_brand)
    out["form"] = names.map(get_form)
    out["audience"] = names.map(get_audience)
    return validate_features(out[FEATURE_COLUMNS])


def validate_features(X):
    """Kontrak fitur: nama, urutan, tipe, dan nilai yang diizinkan."""
    if list(X.columns) != FEATURE_COLUMNS:
        raise ValueError(f"Kolom harus {FEATURE_COLUMNS}, diterima {list(X.columns)}")
    q = pd.to_numeric(X["quantity"], errors="raise")
    if ((q <= 0) | np.isinf(q)).any():
        raise ValueError("quantity harus angka positif atau kosong (NaN)")
    if not X[list(FLAGS)].isin([0, 1]).all().all():
        raise ValueError("fitur klaim harus bernilai 0 atau 1")
    if X[CATEGORICAL].isna().any().any():
        raise ValueError("fitur kategori tidak boleh kosong")
    return X.astype({"quantity": float, **{c: int for c in FLAGS}, **{c: str for c in CATEGORICAL}})
