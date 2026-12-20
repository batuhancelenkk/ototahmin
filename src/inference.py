"""Turkish web fields to the exact training schema; values remain in TRY."""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load_json(name):
    return json.loads((ROOT / "reports" / name).read_text(encoding="utf-8"))


def number_tr(value, decimals=0):
    return f"{value:,.{decimals}f}".replace(",", "_").replace(".", ",").replace("_", ".")


def make_input(*, brand, series, variant, year, km, fuel, transmission, body, color, seller,
               engine=None, power=None, replaced=None, painted=None):
    if not brand or not series:
        raise ValueError("Marka ve seri seçin.")
    if not np.isfinite(year) or int(year)!=year or not 1980<=year<=2025:
        raise ValueError("Model yılı 1980–2025 aralığında olmalı.")
    if not np.isfinite(km) or not 0<=km<=1_000_000:
        raise ValueError("Kilometre 0–1.000.000 aralığında olmalı.")
    for label,value in [("Motor hacmi",engine),("Motor gücü",power),("Değişen parça",replaced),("Boyalı parça",painted)]:
        if value is not None and (not np.isfinite(value) or value<0):
            raise ValueError(f"{label} negatif veya sonsuz olamaz.")
    for value in [replaced,painted]:
        if value is not None and (int(value)!=value or value>12):
            raise ValueError("Parça sayıları 0–12 arasında tam sayı olmalı.")
    return pd.DataFrame([{"marka":brand,"seri":series,"model":variant,"yil":int(year),"kilometre":float(km),
                          "yakit_tipi":fuel,"vites_tipi":transmission,"kasa_tipi":body,"renk":color,"kimden":seller,
                          "motor_hacmi":engine if engine else np.nan,"motor_gucu":power if power else np.nan,
                          "degisen_sayisi":np.nan if replaced is None else replaced,"boyali_sayisi":np.nan if painted is None else painted}])


def predict_price(model,row):
    value=float(model.predict(row)[0])
    if not np.isfinite(value) or value<0:
        raise ValueError("Bu bilgilerle geçerli fiyat üretilemedi.")
    return value
