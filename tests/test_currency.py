import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from format_currency import USD_TO_IDR, idr, rupiah

def test_konversi():
    assert USD_TO_IDR == 18417
    assert idr(1) == 18417
    assert rupiah(1) == "Rp18.417"
