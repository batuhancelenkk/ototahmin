import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.data import read_raw
import catboost,streamlit,sklearn,matplotlib,seaborn,joblib
if __name__=='__main__':
    d=read_raw();assert d.shape==(50755,16);assert d.yil.max()==2025
    from src.december import data
    dec,stats=data()
    assert len(dec)==253040 and dec.brand.nunique()==26
    print('Setup OK: December 2025 and June archive.')
