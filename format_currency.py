"""Konversi tampilan harga USD ke Rupiah; model tetap dilatih pada USD."""
USD_TO_IDR = 18_417  # Kurs referensi BI 17 Desember 2026
RATE_DATE = "17 Desember 2026"

def idr(value):
    return float(value) * USD_TO_IDR

def rupiah(value, decimals=0):
    amount = idr(value)
    return f"Rp{amount:,.{decimals}f}".replace(",", ".")
