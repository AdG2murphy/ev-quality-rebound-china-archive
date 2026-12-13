import pandas as pd
from pathlib import Path

_CSV = Path(__file__).resolve().parents[1] / "raw" / "forward_model_coefficients.csv"
_df = pd.read_csv(_CSV, encoding="utf-8-sig")
_VAL = {str(r["coef"]): float(r["value"]) for _, r in _df.iterrows()}

A00_CD = _VAL.pop("A00_CD")
A00_W = _VAL.pop("A00_W")
A00_H = _VAL.pop("A00_H")
COEF = _VAL

def seat_tier(fc: float) -> float:
    if fc <= 4.5: return COEF["w_seat16"]
    if fc <= 9.5: return COEF["w_seat25"]
    return COEF["w_seat32"]
